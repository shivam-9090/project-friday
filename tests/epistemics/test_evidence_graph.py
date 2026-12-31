"""P2.1.2 — what holds a belief up, and what happens when you take it away.

Acceptance criterion from plan.exucation.md:

    deleting or expiring evidence updates dependent belief confidence; no
    belief can exist without at least one evidence link.

`5th.talk.md` §2 asks that everything FRIDAY knows carries WHAT, WHY, SOURCE,
CONFIDENCE, AGE, AUTHORITY, CONTRADICTIONS and EXPIRY. The WHY is this module:
a belief that cannot say what supports it is an assertion, and an assertion
that arrived from a tool is indistinguishable from one the model invented.

The half worth the most care is retraction. Subtracting an update is not
generally possible, so withdrawing evidence recomputes from the prior rather
than nudging back by an approximate inverse — an approximation would leave the
number quietly wrong in a way nobody could trace, which is a belief you cannot
un-believe.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from friday_core.epistemics.beliefs import (  # noqa: E402
    Alternative, Direction, Evidence)
from friday_core.epistemics.graph import (  # noqa: E402
    EvidenceGraph, MissingEvidence, Retraction)


def _timeout(**kw) -> Evidence:
    kw.setdefault("summary", "connection timeout at 01:12")
    kw.setdefault("source", "redis_health_tool")
    kw.setdefault("direction", Direction.SUPPORTS)
    kw.setdefault("source_reliability", 0.98)
    return Evidence(**kw)


def _recovered(**kw) -> Evidence:
    kw.setdefault("summary", "health check succeeded")
    kw.setdefault("source", "redis_health_tool")
    kw.setdefault("direction", Direction.CONTRADICTS)
    kw.setdefault("source_reliability", 0.98)
    return Evidence(**kw)


def _graph_with_redis():
    graph = EvidenceGraph()
    belief = graph.believe(
        "redis_unhealthy", _timeout(), probability=0.61,
        source="redis_health_tool", source_reliability=0.98,
        alternatives=[Alternative("network_transient_failure", 0.29),
                      Alternative("backend_dns_issue", 0.10)])
    return graph, belief


# ── no belief without evidence ──────────────────────────────────────────────

def test_a_belief_with_nothing_behind_it_is_refused():
    """Enforced at the door, not documented as a convention. A claim with no
    source survives longest precisely because there is nothing to check."""
    graph = EvidenceGraph()

    with pytest.raises(MissingEvidence):
        graph.believe("redis is broken", [])


def test_the_refusal_says_why():
    graph = EvidenceGraph()

    with pytest.raises(MissingEvidence) as exc:
        graph.believe("redis is broken", None)

    assert "nothing can ever contradict it" in str(exc.value)


def test_one_piece_of_evidence_is_enough():
    graph = EvidenceGraph()

    belief = graph.believe("redis_unhealthy", _timeout())

    assert len(belief.evidence) == 1


def test_the_store_never_holds_an_unsupported_belief():
    graph, _ = _graph_with_redis()

    assert graph.unsupported() == []


# ── every belief can say why ────────────────────────────────────────────────

def test_a_belief_can_enumerate_what_supports_it():
    graph, belief = _graph_with_redis()

    evidence = graph.evidence_for(belief.id)

    assert [e.summary for e in evidence] == ["connection timeout at 01:12"]


def test_the_why_view_carries_section_twos_fields():
    graph, belief = _graph_with_redis()

    view = graph.why(belief.id)

    for key in ("what", "why", "source", "confidence", "age_seconds",
                "last_verified", "expires_at"):
        assert key in view, f"§2's `{key}` is missing"
    assert view["what"] == "redis_unhealthy"
    assert view["why"][0]["source"] == "redis_health_tool"


def test_the_why_view_separates_support_from_contradiction():
    """§2's CONTRADICTIONS. A belief held up by four checks and knocked by
    three is a different object from one held up by four alone."""
    graph, belief = _graph_with_redis()
    graph.observe(belief.id, _recovered())

    view = graph.why(belief.id)

    assert view["supporting"] == 1
    assert view["contradicting"] == 1


def test_asking_about_an_unknown_belief_returns_nothing_rather_than_inventing():
    assert EvidenceGraph().why("bel_nope") == {}


# ── one observation, many beliefs ───────────────────────────────────────────

def test_evidence_is_shared_rather_than_copied():
    """"The container is not running" supports backend_down and contradicts
    deploy_succeeded at the same time."""
    graph = EvidenceGraph()
    observation = Evidence("container is not running", "docker",
                           Direction.SUPPORTS)
    down = graph.believe("backend_down", observation)
    graph.believe("deploy_succeeded", Evidence("ci reported green", "github"))
    graph.observe(
        [b for b in graph.beliefs() if b.claim == "deploy_succeeded"][0].id,
        Evidence(observation.summary, observation.source,
                 Direction.CONTRADICTS, id=observation.id))

    resting = graph.beliefs_resting_on(observation.id)

    assert {b.claim for b in resting} == {"backend_down", "deploy_succeeded"}
    assert down.id in {b.id for b in resting}


def test_identity_is_shared_but_direction_is_not():
    """One observation with one id, whose MEANING depends on the claim. This
    is what makes it a graph rather than two lists — and getting it wrong made
    a failed deploy more likely to have succeeded, because the second belief
    inherited the first caller's direction."""
    graph = EvidenceGraph()
    observation = Evidence("container is not running", "docker",
                           Direction.SUPPORTS)
    down = graph.believe("backend_down", Evidence("slow", "probe"),
                         probability=0.5)
    deploy = graph.believe("deploy_succeeded", Evidence("ci green", "github"),
                           probability=0.9)

    graph.observe(down.id, observation)
    graph.observe(deploy.id, Evidence("container is not running", "docker",
                                      Direction.CONTRADICTS,
                                      id=observation.id))

    assert down.probability > 0.5, "it should support backend_down"
    assert deploy.probability < 0.9, "it should contradict deploy_succeeded"
    assert len(graph.beliefs_resting_on(observation.id)) == 2


# ── retraction ──────────────────────────────────────────────────────────────

def test_retracting_evidence_moves_the_belief_back():
    """The acceptance criterion."""
    graph, belief = _graph_with_redis()
    recovery = _recovered()
    graph.observe(belief.id, recovery)
    assert round(belief.probability, 2) == 0.19

    graph.retract(recovery.id, reason="that check was against the wrong host")

    assert round(belief.probability, 2) == 0.61


def test_retraction_is_exact_rather_than_approximate():
    """Replayed from the prior, so the number is what it would have been if
    the observation had never been made."""
    graph, belief = _graph_with_redis()
    extra = _recovered()
    graph.observe(belief.id, extra)
    for _ in range(4):
        graph.observe(belief.id, _recovered())
    with_extra = belief.probability

    graph.retract(extra.id)
    without = belief.probability

    graph2, belief2 = _graph_with_redis()
    for _ in range(4):
        graph2.observe(belief2.id, _recovered())

    assert without == pytest.approx(belief2.probability, abs=1e-12)
    assert without != with_extra


def test_the_alternatives_move_back_too():
    graph, belief = _graph_with_redis()
    recovery = _recovered()
    graph.observe(belief.id, recovery)

    graph.retract(recovery.id)

    assert [round(a.probability, 4) for a in belief.alternatives] == [0.29, 0.10]


def test_retraction_reports_what_it_moved():
    graph, belief = _graph_with_redis()
    recovery = _recovered()
    graph.observe(belief.id, recovery)

    retraction = graph.retract(recovery.id, reason="wrong host")

    assert isinstance(retraction, Retraction)
    assert retraction.changed_anything is True
    assert retraction.moved[0][0] == belief.id
    assert retraction.reason == "wrong host"


def test_one_retraction_moves_every_belief_resting_on_it():
    """The reason this cannot be done by hand: one withdrawn observation moves
    several claims at once, in different directions."""
    graph = EvidenceGraph()
    down = graph.believe("backend_down", Evidence("slow response", "probe"),
                         probability=0.5)
    deploy = graph.believe("deploy_succeeded",
                           Evidence("ci green", "github"), probability=0.9)

    # One observation, arriving later, that moves both — in opposite
    # directions.
    observation = Evidence("container is not running", "docker",
                           Direction.SUPPORTS)
    graph.observe(down.id, observation)
    graph.observe(deploy.id, Evidence("container is not running", "docker",
                                      Direction.CONTRADICTS,
                                      id=observation.id))
    assert down.probability > 0.5 and deploy.probability < 0.9

    retraction = graph.retract(observation.id, "the check hit a stale host")

    assert round(down.probability, 6) == 0.5
    assert round(deploy.probability, 6) == 0.9
    assert len(retraction.moved) == 2


def test_retracting_something_that_was_never_recorded_is_not_an_error():
    retraction = EvidenceGraph().retract("ev_nope")

    assert retraction.changed_anything is False


def test_a_retracted_observation_stops_holding_anything_up():
    graph, belief = _graph_with_redis()
    recovery = _recovered()
    graph.observe(belief.id, recovery)

    graph.retract(recovery.id)

    assert graph.beliefs_resting_on(recovery.id) == []
    assert recovery.id not in {e.id for e in graph.evidence_for(belief.id)}


# ── expiry ──────────────────────────────────────────────────────────────────

def test_expired_evidence_stops_counting():
    """An "it responded" from three days ago should not still be holding up a
    belief about a running service."""
    graph, belief = _graph_with_redis()
    graph.observe(belief.id, _recovered(expires_at=time.time() - 1))
    assert round(belief.probability, 2) == 0.19

    graph.expire()

    assert round(belief.probability, 2) == 0.61


def test_live_evidence_is_left_alone():
    graph, belief = _graph_with_redis()
    graph.observe(belief.id, _recovered(expires_at=time.time() + 60))

    assert graph.expire() == []
    assert round(belief.probability, 2) == 0.19


def test_evidence_with_no_expiry_never_expires():
    graph, belief = _graph_with_redis()
    graph.observe(belief.id, _recovered())

    assert graph.expire() == []


def test_expiry_goes_through_the_same_recomputation_as_retraction():
    """A second path here would be a second answer to the same question."""
    source = (ROOT / "friday_core" / "epistemics" / "graph.py").read_text()
    body = source[source.index("def expire"):]
    body = body[:body.index("\n    def ", 10)]

    assert "self.retract(" in body


def test_expiry_records_its_reason():
    graph, belief = _graph_with_redis()
    graph.observe(belief.id, _recovered(expires_at=time.time() - 1))

    retractions = graph.expire()

    assert retractions[0].reason == "evidence expired"


def test_expiry_can_be_evaluated_at_a_given_time():
    graph, belief = _graph_with_redis()
    graph.observe(belief.id, _recovered(expires_at=1000.0))

    assert graph.expire(now=999.0) == []
    assert len(graph.expire(now=1001.0)) == 1


# ── forgetting a belief ─────────────────────────────────────────────────────

def test_forgetting_a_belief_leaves_the_observation_standing():
    """The observation still happened, and other beliefs may rest on it."""
    graph, belief = _graph_with_redis()
    evidence_id = belief.evidence[0].id

    assert graph.forget(belief.id) is True
    assert graph.belief(belief.id) is None
    assert graph.beliefs_resting_on(evidence_id) == []


def test_forgetting_something_unknown_is_not_an_error():
    assert EvidenceGraph().forget("bel_nope") is False


# ── bookkeeping ─────────────────────────────────────────────────────────────

def test_the_graph_reports_its_size():
    graph, belief = _graph_with_redis()
    graph.observe(belief.id, _recovered())

    stats = graph.stats()

    assert stats["beliefs"] == 1
    assert stats["evidence"] == 2
    assert stats["unsupported"] == 0


def test_retractions_are_kept_as_a_record():
    """Why a number changed is as important as what it changed to."""
    graph, belief = _graph_with_redis()
    recovery = _recovered()
    graph.observe(belief.id, recovery)

    graph.retract(recovery.id, "wrong host")

    assert graph.retractions[-1].reason == "wrong host"
    assert graph.stats()["retractions"] == 1


# ── losing the last support ─────────────────────────────────────────────────

def test_retracting_the_last_support_leaves_the_belief_groundless():
    """Not a number adjustment. A claim with nothing behind it is a different
    and worse state than a claim with a low probability — nothing can ever
    contradict it, because there is nothing to check."""
    graph, belief = _graph_with_redis()

    graph.retract(belief.evidence[0].id, "the tool was reading a stale cache")

    assert graph.unsupported() == [belief]


def test_pruning_drops_groundless_beliefs():
    graph, belief = _graph_with_redis()
    graph.retract(belief.evidence[0].id, "stale cache")

    dropped = graph.prune()

    assert dropped == [belief]
    assert graph.belief(belief.id) is None
    assert graph.unsupported() == []


def test_pruning_leaves_supported_beliefs_alone():
    graph, belief = _graph_with_redis()
    graph.observe(belief.id, _recovered())

    assert graph.prune() == []
    assert graph.belief(belief.id) is belief


def test_pruning_is_separate_from_retracting():
    """A belief losing its last support is worth seeing before it disappears;
    deleting it inside a retraction would make "where did that go?"
    unanswerable."""
    source = (ROOT / "friday_core" / "epistemics" / "graph.py").read_text()
    body = source[source.index("    def retract"):]
    body = body[:body.index("\n    def ", 10)]

    assert "prune" not in body


# ── a stated probability already accounts for its reasons ───────────────────

def test_founding_evidence_is_not_counted_twice():
    """A caller saying "redis_unhealthy at 0.61, because of a timeout at
    01:12" is giving a number AND its reason. Folding the reason in again
    takes the belief to 0.88, which is nobody's assessment."""
    graph, belief = _graph_with_redis()

    assert belief.probability == 0.61


def test_founding_evidence_is_still_enumerable():
    """Not counted twice is not the same as not recorded — §2's WHY needs
    it."""
    graph, belief = _graph_with_redis()

    assert len(graph.evidence_for(belief.id)) == 1
    assert graph.why(belief.id)["why"][0]["summary"] == "connection timeout at 01:12"


def test_later_observations_are_folded():
    graph, belief = _graph_with_redis()

    graph.observe(belief.id, _recovered())

    assert round(belief.probability, 2) == 0.19
