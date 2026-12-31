"""P2.1.4 — the epistemic ledger.

Acceptance criterion from plan.exucation.md:

    the two worked examples (observed backend health vs inferred user intent)
    render with visibly different authority and confidence.

`5th.talk.md` §2 gives both, then says "very different":

    FACT       Production backend is healthy      Confidence 0.992
               Authority SYSTEM_OBSERVATION       Expires 2 minutes

    FACT       Shivam probably wants to continue mobile work
               Confidence 0.78                    Authority INFERENCE

Both useful. Only one is a fact — and the difference is NOT the confidence.
0.992 against 0.78 is a smaller gap than it looks, and a sufficiently
confident inference would close it entirely. The difference is AUTHORITY,
which is why §2 lists it as its own field instead of folding it into the
number.

This view exists so that difference survives contact with the model. GPT-OSS
receives claims as text; if "backend healthy (0.99)" and "he wants to continue
mobile work (0.99)" arrive in the same shape, it will treat them the same way
and act on a guess as though it had checked.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from friday_core.epistemics.beliefs import (  # noqa: E402
    AUTHORITY_ORDER, Authority, Direction, Evidence, weakest_authority)
from friday_core.epistemics.contradictions import ContradictionManager  # noqa: E402
from friday_core.epistemics.graph import EvidenceGraph  # noqa: E402
from friday_core.epistemics.ledger import EpistemicLedger, LedgerEntry  # noqa: E402

NOW = 1_700_000_000.0


def _worked_examples():
    """§2's two entries, verbatim."""
    graph = EvidenceGraph()
    graph.believe(
        "production backend is healthy",
        [Evidence("container health check", "docker", source_reliability=0.99),
         Evidence("API /health response", "http_probe", source_reliability=0.99),
         Evidence("database reachable", "postgres", source_reliability=0.99)],
        probability=0.992, source="docker",
        last_verified=NOW - 42, expires_at=NOW + 120)
    graph.believe(
        "shivam probably wants to continue mobile work",
        [Evidence("last project", "history", authority=Authority.INFERENCE),
         Evidence("recent conversation", "history", authority=Authority.INFERENCE),
         Evidence("office arrival", "calendar", authority=Authority.INFERENCE)],
        probability=0.78, source="user_model", last_verified=NOW)
    return graph


# ── the acceptance criterion ────────────────────────────────────────────────

def test_the_two_worked_examples_render_with_different_authority():
    ledger = EpistemicLedger(_worked_examples())

    observed, inferred = ledger.entries(now=NOW)

    assert observed.authority_label == "SYSTEM_OBSERVATION"
    assert inferred.authority_label == "INFERENCE"


def test_only_one_of_them_is_a_fact():
    """The distinction §2 draws, and it is not about the number."""
    ledger = EpistemicLedger(_worked_examples())

    observed, inferred = ledger.entries(now=NOW)

    assert observed.is_fact is True
    assert inferred.is_fact is False


def test_the_confidences_are_the_ones_in_the_spec():
    ledger = EpistemicLedger(_worked_examples())

    observed, inferred = ledger.entries(now=NOW)

    assert round(observed.confidence, 3) == 0.992
    assert round(inferred.confidence, 2) == 0.78


def test_the_rendered_entry_matches_the_spec_layout():
    ledger = EpistemicLedger(_worked_examples())

    text = ledger.entries(now=NOW)[0].render()

    assert text.startswith("FACT")
    assert "production backend is healthy" in text
    assert "container health check" in text
    assert "0.992" in text
    assert "42 seconds ago" in text
    assert "SYSTEM_OBSERVATION" in text
    assert "2 minutes" in text


def test_the_inference_renders_as_a_belief_not_a_fact():
    ledger = EpistemicLedger(_worked_examples())

    text = ledger.entries(now=NOW)[1].render()

    assert text.startswith("BELIEF")
    assert "INFERENCE" in text


def test_all_eight_fields_are_present():
    """§2 lists exactly these."""
    ledger = EpistemicLedger(_worked_examples())

    payload = ledger.entries(now=NOW)[0].as_dict()

    for key in ("what", "why", "source", "confidence", "age_seconds",
                "authority", "contradictions", "expires_in"):
        assert key in payload, f"§2's `{key}` is missing"


# ── authority is not confidence ─────────────────────────────────────────────

def test_a_very_confident_inference_is_still_an_inference():
    """The whole reason authority is a separate field. Collapsing the two is
    how a guess with a high score starts outranking a measurement."""
    graph = EvidenceGraph()
    graph.believe("he wants to keep working", Evidence(
        "pattern", "history", authority=Authority.INFERENCE), probability=0.999)

    entry = EpistemicLedger(graph).entries()[0]

    assert entry.confidence > 0.99
    assert entry.is_fact is False


def test_the_ledger_sorts_by_standing_before_confidence():
    """A list sorted by number alone puts a confident guess above a
    measurement, which is the confusion §2's two examples exist to prevent."""
    graph = EvidenceGraph()
    graph.believe("guessed", Evidence("hunch", "model",
                                      authority=Authority.MODEL),
                  probability=0.99)
    graph.believe("measured", Evidence("checked", "tool",
                                       authority=Authority.OBSERVATION),
                  probability=0.60)

    entries = EpistemicLedger(graph).entries()

    assert entries[0].what == "measured"
    assert entries[1].what == "guessed"


def test_authority_is_derived_from_the_evidence_not_asserted():
    """So it cannot drift from what actually supports the claim."""
    graph = EvidenceGraph()
    graph.believe("x", Evidence("someone said", "chat",
                                authority=Authority.EXTERNAL))

    assert EpistemicLedger(graph).entries()[0].authority is Authority.EXTERNAL


def test_a_chain_is_only_as_strong_as_its_weakest_link():
    """An inference drawn from a direct observation is still an inference.
    Taking the STRONGEST would let one measurement launder any amount of
    guessing attached to it."""
    graph = EvidenceGraph()
    graph.believe("x", [
        Evidence("checked", "tool", authority=Authority.OBSERVATION),
        Evidence("therefore", "model", authority=Authority.INFERENCE)])

    assert EpistemicLedger(graph).entries()[0].authority is Authority.INFERENCE


def test_the_weakest_of_nothing_is_the_weakest_thing_there_is():
    assert weakest_authority([]) is Authority.MODEL


def test_a_belief_with_only_contradicting_evidence_rests_on_nothing():
    """Whatever the number says, nothing positively supports it."""
    graph = EvidenceGraph()
    belief = graph.believe("x", Evidence("checked", "tool"))
    belief.evidence.clear()
    belief.observe(Evidence("no", "tool", Direction.CONTRADICTS))

    assert belief.authority is Authority.MODEL


def test_the_authority_order_runs_from_observed_to_asserted():
    assert AUTHORITY_ORDER[0] is Authority.OBSERVATION
    assert AUTHORITY_ORDER[-1] is Authority.MODEL


def test_each_authority_carries_its_meaning_in_words():
    """Handed to the model so it does not have to infer the semantics of an
    enum name."""
    graph = EvidenceGraph()
    graph.believe("x", Evidence("hunch", "model", authority=Authority.MODEL))

    payload = EpistemicLedger(graph).entries()[0].as_dict()

    assert payload["authority_meaning"] == "asserted with nothing behind it"


# ── contradictions appear in the entry ──────────────────────────────────────

def test_a_disputed_belief_says_so():
    graph = EvidenceGraph()
    belief = graph.believe("backend_healthy", Evidence(
        "health tool says up", "health_tool", source_reliability=0.95),
        probability=0.5)
    graph.observe(belief.id, Evidence("probe says down", "container_probe",
                                      Direction.CONTRADICTS,
                                      source_reliability=0.95))
    manager = ContradictionManager()
    manager.scan(graph.beliefs())

    entry = EpistemicLedger(graph, manager).entry(belief)

    assert entry.disputed is True
    assert entry.contradictions


def test_a_disputed_belief_shows_it_when_rendered():
    graph = EvidenceGraph()
    belief = graph.believe("backend_healthy", Evidence(
        "up", "health_tool", source_reliability=0.95), probability=0.5)
    graph.observe(belief.id, Evidence("down", "container_probe",
                                      Direction.CONTRADICTS,
                                      source_reliability=0.95))
    manager = ContradictionManager()
    manager.scan(graph.beliefs())

    text = EpistemicLedger(graph, manager).entry(belief).render()

    assert "Contradictions" in text


def test_a_resolved_contradiction_stops_showing():
    graph = EvidenceGraph()
    belief = graph.believe("x", Evidence("up", "a", source_reliability=0.95),
                           probability=0.5)
    graph.observe(belief.id, Evidence("down", "b", Direction.CONTRADICTS,
                                      source_reliability=0.95))
    manager = ContradictionManager()
    found = manager.scan(graph.beliefs())[0]
    manager.resolve(found.id, by="shivam", reason="b was stale")

    assert EpistemicLedger(graph, manager).entry(belief).disputed is False


def test_a_ledger_with_no_contradiction_manager_still_works():
    """It is an optional collaborator, not a requirement."""
    entry = EpistemicLedger(_worked_examples()).entries(now=NOW)[0]

    assert entry.contradictions == []
    assert entry.disputed is False


# ── age and expiry ──────────────────────────────────────────────────────────

def test_expiry_is_reported_as_time_remaining():
    ledger = EpistemicLedger(_worked_examples())

    assert round(ledger.entries(now=NOW)[0].expires_in) == 120


def test_an_expired_belief_is_marked_stale():
    graph = EvidenceGraph()
    graph.believe("x", Evidence("checked", "tool"), expires_at=NOW - 60)

    entry = EpistemicLedger(graph).entries(now=NOW)[0]

    assert entry.stale is True
    assert "expired" in entry.render()


def test_a_belief_that_never_expires_says_to_check_that_is_deliberate():
    """Most observations about a running system are true for minutes. A
    permanent one is usually a mistake."""
    graph = EvidenceGraph()
    graph.believe("x", Evidence("checked", "tool"))

    assert "check this is deliberate" in EpistemicLedger(graph).entries()[0].render()


def test_a_clock_skew_does_not_render_as_negative_time():
    """"verified -0 seconds ago" reads as a bug in the ledger rather than a
    rounding artefact."""
    graph = EvidenceGraph()
    graph.believe("x", Evidence("checked", "tool"), last_verified=NOW + 5)

    assert "-" not in EpistemicLedger(graph).entries(now=NOW)[0].render().split(
        "Last verified")[1].split("\n")[1]


# ── changing her mind is visible ────────────────────────────────────────────

def test_the_entry_shows_when_a_rival_has_overtaken_the_claim():
    """Filed under one claim, currently believing another — a system that
    stored a sentence would still be repeating the sentence."""
    from friday_core.epistemics.beliefs import Alternative

    graph = EvidenceGraph()
    belief = graph.believe(
        "redis_unhealthy", Evidence("timeout", "redis_health_tool",
                                    source_reliability=0.98),
        probability=0.61,
        alternatives=[Alternative("network_transient_failure", 0.29),
                      Alternative("backend_dns_issue", 0.10)])
    graph.observe(belief.id, Evidence("health check succeeded",
                                      "redis_health_tool",
                                      Direction.CONTRADICTS,
                                      source_reliability=0.98))

    payload = EpistemicLedger(graph).entry(belief).as_dict()

    assert payload["leading"] == "network_transient_failure"
    assert payload["changed_mind"] is True


# ── the whole view ──────────────────────────────────────────────────────────

def test_the_ledger_counts_what_it_holds():
    payload = EpistemicLedger(_worked_examples()).as_dict(now=NOW)

    assert payload["counts"] == {"total": 2, "facts": 1, "disputed": 0,
                                 "stale": 0}


def test_facts_can_be_read_on_their_own():
    ledger = EpistemicLedger(_worked_examples())

    facts = ledger.facts(now=NOW)

    assert [f.what for f in facts] == ["production backend is healthy"]


def test_an_empty_ledger_says_so_rather_than_rendering_nothing():
    assert EpistemicLedger(EvidenceGraph()).render() == "Nothing is believed yet."


def test_the_ledger_reads_rather_than_computes():
    """Every field comes from the belief, the graph or the contradiction
    manager, so the view cannot drift from what those three hold."""
    source = (ROOT / "friday_core" / "epistemics" / "ledger.py").read_text()

    for forbidden in ("def observe", "def retract", "probability =", ".resolve("):
        assert forbidden not in source, f"the ledger is doing {forbidden}"


# ── the process-wide ledger and the dashboard ───────────────────────────────

def test_there_is_one_belief_store_per_process():
    """Same reason as the conversation runtime and the capture device: two
    stores means subsystems reasoning from different pictures of the world."""
    from friday_core import epistemics

    epistemics.reset()
    try:
        assert epistemics.graph() is epistemics.graph()
        assert epistemics.contradictions() is epistemics.contradictions()
    finally:
        epistemics.reset()


def test_the_shared_ledger_reads_the_shared_graph():
    from friday_core import epistemics

    epistemics.reset()
    try:
        epistemics.graph().believe("x", Evidence("checked", "tool"))

        assert [e.what for e in epistemics.ledger().entries()] == ["x"]
    finally:
        epistemics.reset()


def test_scanning_surfaces_disagreements_across_everything_believed():
    from friday_core import epistemics

    epistemics.reset()
    try:
        belief = epistemics.graph().believe(
            "backend_healthy",
            Evidence("up", "health_tool", source_reliability=0.95),
            probability=0.5)
        epistemics.graph().observe(belief.id, Evidence(
            "down", "container_probe", Direction.CONTRADICTS,
            source_reliability=0.95))

        found = epistemics.scan()

        assert len(found) == 1
        assert epistemics.ledger().entry(belief).disputed is True
    finally:
        epistemics.reset()


def test_resetting_drops_everything():
    from friday_core import epistemics

    epistemics.reset()
    epistemics.graph().believe("x", Evidence("checked", "tool"))
    epistemics.reset()

    assert epistemics.graph().beliefs() == []


def test_the_dashboard_endpoint_exists_and_requires_auth():
    main = (ROOT / "apps" / "api" / "main.py").read_text()
    handler = main[main.index('@app.get("/api/beliefs")'):]
    handler = handler[:handler.index("\n@app.", 1)]

    assert "verify_dashboard_auth" in handler


def test_the_endpoint_scans_before_rendering():
    """A ledger that renders stale disagreement counts is worse than one that
    renders none — it looks settled."""
    main = (ROOT / "apps" / "api" / "main.py").read_text()
    handler = main[main.index('@app.get("/api/beliefs")'):]
    handler = handler[:handler.index("\n@app.", 1)]

    assert handler.index("epistemics.scan()") < handler.index("ledger()")


def test_the_endpoint_returns_the_open_contradictions_too():
    main = (ROOT / "apps" / "api" / "main.py").read_text()
    handler = main[main.index('@app.get("/api/beliefs")'):]
    handler = handler[:handler.index("\n@app.", 1)]

    assert "open_contradictions()" in handler
