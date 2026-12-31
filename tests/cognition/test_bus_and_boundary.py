"""P2.3.2 / P2.3.3 — the bus, the ledger bridge, and the language boundary.

Acceptance criteria from plan.exucation.md:

    P2.3.2: belief updates from the tool layer reach the ledger with no
            natural-language step.
    P2.3.3: measured reduction in model invocations per turn on a fixed replay
            corpus, with no regression in task success.

§4's closing line is the whole of P2.3.3: "only ambiguous parts go through
language-model reasoning". The mistake worth naming is that the test is NOT
difficulty — that intuition is backwards. Correlating forty spans to find
which stage regressed is hard and fully determined by data we hold; a model
asked to do it produces a plausible answer nobody can check. Deciding whether
"sort it out" meant the deploy or the mailbox is trivial for a person and
genuinely undecidable from the data.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from friday_core import epistemics  # noqa: E402
from friday_core.cognition import bridge, ir  # noqa: E402
from friday_core.cognition.boundary import (  # noqa: E402
    BoundaryStats, Question, Route, route)
from friday_core.cognition.bus import CognitiveBus  # noqa: E402
from friday_core.cognition.ir import EventType, InvalidEvent  # noqa: E402
from friday_core.epistemics.beliefs import Authority, Direction  # noqa: E402


@pytest.fixture(autouse=True)
def _clean():
    from friday_core.cognition import bus as bus_module

    epistemics.reset()
    bus_module.reset()
    yield
    epistemics.reset()
    bus_module.reset()


# ── the bus ─────────────────────────────────────────────────────────────────

def test_a_publisher_does_not_need_to_know_who_is_listening():
    bus = CognitiveBus()
    seen = []
    bus.subscribe(seen.append, name="a")
    bus.subscribe(seen.append, name="b")

    bus.publish(ir.observation("service.redis", "up", "tool.docker"))

    assert len(seen) == 2


def test_subscribers_can_filter_by_type():
    bus = CognitiveBus()
    beliefs = []
    bus.subscribe(beliefs.append, types=(EventType.BELIEF_UPDATE,), name="l")

    bus.publish(ir.observation("x", "y", "tool"))
    bus.publish(ir.belief_update("x", "y", "z", 0.5))

    assert len(beliefs) == 1


def test_subscribers_can_filter_by_entity_prefix():
    """Dotted entities exist so a consumer can subscribe to a family without
    parsing English."""
    bus = CognitiveBus()
    services = []
    bus.subscribe(services.append, prefix="service.", name="s")

    bus.publish(ir.observation("service.redis", "up", "tool"))
    bus.publish(ir.observation("user.shivam", "present", "tool"))

    assert len(services) == 1


def test_a_broken_subscriber_cannot_stop_a_belief_being_recorded():
    """The alternative inverts the importance of the two."""
    bus = CognitiveBus()
    good = []
    bus.subscribe(lambda e: (_ for _ in ()).throw(RuntimeError("hud died")),
                  name="hud")
    bus.subscribe(good.append, name="ledger")

    bus.publish(ir.observation("x", "y", "tool"))

    assert len(good) == 1
    assert bus.errors[0][0] == "hud"


def test_a_failing_subscriber_is_recorded_not_forgotten():
    """A listener that silently stopped working is indistinguishable from one
    with nothing to do."""
    bus = CognitiveBus()
    bus.subscribe(lambda e: 1 / 0, name="broken")

    bus.publish(ir.observation("x", "y", "tool"))

    assert bus.subscribers()[0].failed == 1
    assert "ZeroDivisionError" in bus.errors[0][1]


def test_an_invalid_event_is_refused_at_the_boundary():
    """Structure checked only by convention becomes English again, one
    optional field at a time."""
    bus = CognitiveBus()

    with pytest.raises(InvalidEvent):
        bus.publish(ir.belief_update("x", "y", "z", 5.0))

    assert bus.stats()["rejected"] == 1
    assert bus.stats()["published"] == 0


def test_unsubscribing_stops_delivery():
    bus = CognitiveBus()
    seen = []
    off = bus.subscribe(seen.append)

    off()
    bus.publish(ir.observation("x", "y", "tool"))

    assert seen == []


def test_who_would_receive_this_is_answerable_without_running_anyone():
    """"Why did nothing happen?" is otherwise unanswerable."""
    bus = CognitiveBus()
    bus.subscribe(lambda e: None, prefix="service.", name="ledger")
    bus.subscribe(lambda e: None, prefix="user.", name="profile")

    listeners = bus.listeners_for(ir.observation("service.redis", "up", "tool"))

    assert listeners == ["ledger"]


def test_the_causal_chain_can_be_read_back():
    """`caused_by` turns a stream into a chain; this is what reads it."""
    bus = CognitiveBus()
    seen_timeout = bus.publish(ir.observation("service.redis", "timeout", "tool"))
    degraded = bus.publish(
        ir.belief_update("service.redis", "health", "DEGRADED", 0.87)
        .because_of(seen_timeout))
    goal = bus.publish(ir.candidate_goal("restore_backend", 0.78)
                       .because_of(degraded))

    chain = bus.chain(goal.id)

    assert [e.type for e in chain] == [EventType.OBSERVATION,
                                       EventType.BELIEF_UPDATE,
                                       EventType.CANDIDATE_GOAL]


def test_the_history_is_bounded():
    """A debugging window, not a store — the episode store and the evidence
    graph are where things are kept."""
    bus = CognitiveBus(history=10)

    for i in range(50):
        bus.publish(ir.observation(f"x{i}", "y", "tool"))

    assert len(bus.history) == 10
    assert bus.stats()["published"] == 50


# ── the ledger bridge (P2.3.2's acceptance) ─────────────────────────────────

def test_a_tool_observation_reaches_the_ledger_with_no_language_step():
    """The literal criterion."""
    from friday_core.cognition import bus as bus_module

    bridge.install()
    bus_module.publish(ir.belief_update("service.redis", "health", "DEGRADED",
                                        0.87, source="tool.docker"))

    entries = epistemics.ledger().entries()

    assert [e.what for e in entries] == ["service.redis.health"]
    assert round(entries[0].confidence, 2) == 0.87


def test_the_belief_carries_observation_authority_not_model_authority():
    """A bridge that recorded everything as a verified tool reading would be a
    hole through the lattice — and an invisible one, because the ledger would
    look correct."""
    from friday_core.cognition import bus as bus_module

    bridge.install()
    bus_module.publish(ir.observation("service.redis", "up", "tool.docker"))

    assert epistemics.ledger().entries()[0].authority is Authority.OBSERVATION


def test_a_web_sourced_observation_does_not_get_tool_standing():
    from friday_core.cognition import bus as bus_module

    bridge.install()
    bus_module.publish(ir.observation("release.version", "3.2", "web.github"))

    assert epistemics.ledger().entries()[0].authority is Authority.EXTERNAL


def test_an_unknown_source_gets_the_weakest_standing():
    """The right default for something nobody has vouched for."""
    assert bridge.origin_of("something_new").value == "model_inference"


def test_a_low_confidence_update_counts_against_the_claim():
    """Recording it as support would move the number the wrong way — a bug
    that looks like a bad update rule."""
    event = ir.belief_update("service.redis", "health", "UP", 0.2,
                             source="tool.docker")

    assert bridge.evidence_from(event).direction is Direction.CONTRADICTS


def test_a_second_observation_updates_the_same_belief():
    from friday_core.cognition import bus as bus_module

    bridge.install()
    bus_module.publish(ir.belief_update("service.redis", "health", "DEGRADED",
                                        0.87, source="tool.docker"))
    bus_module.publish(ir.belief_update("service.redis", "health", "UP", 0.1,
                                        source="tool.docker"))

    entries = epistemics.ledger().entries()

    assert len(entries) == 1
    assert entries[0].confidence < 0.87


def test_goals_and_predictions_do_not_become_beliefs():
    """A proposal is not a claim about the world, and recording one as a claim
    puts things in the ledger that were never asserted."""
    from friday_core.cognition import bus as bus_module

    bridge.install()
    bus_module.publish(ir.candidate_goal("restore_backend", 0.78))
    bus_module.publish(ir.prediction("restart_backend", "healthy", 0.76))

    assert epistemics.ledger().entries() == []


def test_the_summary_is_assembled_from_fields_not_written_by_a_model():
    """The whole point is that nothing passes through language on the way in."""
    event = ir.belief_update("service.redis", "health", "DEGRADED", 0.87,
                             source="tool.docker")

    assert bridge.evidence_from(event).summary == "service.redis.health = DEGRADED"


def test_the_bridge_never_writes_what_the_lattice_refuses():
    """Silently writing it anyway would make the guard decorative."""
    from friday_core.epistemics.provenance import ProvenanceGuard

    graph = epistemics.graph()
    guard = ProvenanceGuard()
    event = ir.observation("user_preference", "formal english", "vault")

    class RefuseEverything(ProvenanceGuard):
        def check(self, *a, **kw):
            return False

    assert bridge.apply(event, graph, RefuseEverything()) is None
    assert graph.beliefs() == []


# ── the language boundary (P2.3.3) ──────────────────────────────────────────

#: The replay corpus. Each entry is (question, expected route) — the fixed set
#: the escalation rate is measured against.
CORPUS = [
    # determined by data already held
    (Question(kind="belief_update"), Route.STRUCTURED),
    (Question(kind="contradiction_check"), Route.STRUCTURED),
    (Question(kind="authority_of"), Route.STRUCTURED),
    (Question(kind="risk_level"), Route.STRUCTURED),
    (Question(kind="turn_complete"), Route.STRUCTURED),
    (Question(kind="tool_classification"), Route.STRUCTURED),
    (Question(kind="regression_detect"), Route.STRUCTURED),
    (Question(kind="expiry"), Route.STRUCTURED),
    (Question(kind="budget_check"), Route.STRUCTURED),
    (Question(kind="route_device"), Route.STRUCTURED),
    (Question(kind="anything", determined=True), Route.STRUCTURED),
    (Question(kind="score_prediction", determined=True), Route.STRUCTURED),
    # irreducibly about meaning
    (Question(kind="intent", utterance="sort it out"), Route.MODEL),
    (Question(kind="reference", utterance="do that one again"), Route.MODEL),
    (Question(kind="phrasing"), Route.MODEL),
    (Question(kind="summarise"), Route.MODEL),
    (Question(kind="explain"), Route.MODEL),
    (Question(kind="plan"), Route.MODEL),
    (Question(kind="unknown", candidates=("the deploy", "the mailbox")),
     Route.MODEL),
    (Question(kind="unknown", utterance="fix it please"), Route.MODEL),
]


def test_every_corpus_entry_routes_as_labelled():
    wrong = [(q.kind, route(q).route, expected)
             for q, expected in CORPUS if route(q).route is not expected]

    assert wrong == []


def test_most_of_the_corpus_never_reaches_the_model():
    """§4's claim is that an IR cuts model calls. This is the number that says
    whether it did."""
    stats = BoundaryStats()
    for question, _expected in CORPUS:
        stats.record(route(question))

    assert stats.escalation_rate <= 0.45
    assert stats.structured >= 10


def test_hard_but_determined_work_stays_structured():
    """The mistake worth naming: the test is not difficulty. Correlating forty
    spans is hard and fully determined; a model asked to do it produces a
    plausible answer nobody can check."""
    assert route(Question(kind="regression_detect")).route is Route.STRUCTURED


def test_easy_but_ambiguous_work_escalates():
    """Trivial for a person, undecidable from the data."""
    assert route(Question(kind="intent", utterance="sort it out")).escalates


def test_a_reference_to_something_unnamed_escalates():
    routing = route(Question(kind="unknown", utterance="do that again"))

    assert routing.escalates
    assert "points at" in routing.ambiguity


def test_several_indistinguishable_candidates_escalate():
    routing = route(Question(kind="unknown",
                             candidates=("the deploy", "the mailbox")))

    assert routing.escalates
    assert "the deploy" in routing.ambiguity


def test_an_escalation_carries_the_question_not_the_situation():
    """So the model decides the ambiguous part rather than reconstructing
    everything from prose."""
    routing = route(Question(kind="unknown",
                             candidates=("the deploy", "the mailbox")))

    assert routing.ambiguity
    assert len(routing.ambiguity) < 120


def test_an_unrecognised_question_escalates_rather_than_being_computed():
    """Computing an answer we have no rule for is how a system invents one."""
    routing = route(Question(kind="something_nobody_thought_of"))

    assert routing.escalates
    assert "no rule covers this" in routing.reason


def test_the_rate_is_reported_rather_than_the_count():
    """A quiet hour and a good boundary look identical in a count."""
    stats = BoundaryStats()
    for question, _ in CORPUS:
        stats.record(route(question))

    payload = stats.as_dict()

    assert payload["total"] == len(CORPUS)
    assert 0 < payload["escalation_rate"] < 1
    assert payload["reasons"]
