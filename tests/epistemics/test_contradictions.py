"""P2.1.3 — when the evidence disagrees, say so.

Acceptance criterion from plan.exucation.md:

    injecting contradictory observations produces a contradiction record, not
    a coin flip.

`5th.talk.md` §2 lists CONTRADICTIONS among the eight things every important
claim must carry. It is the one with no natural home in a probability: a
number expresses *how sure*, and cannot express *whether the thing it is
summarising was disputed*.

Two beliefs, both at 0.5:

    A  nobody has ever checked
    B  the health tool says up, the container probe says down, and FRIDAY
       trusts both at 0.95

Same number, completely different situations. A means "go and find out". B
means something is wrong with the instruments or with the model of the system,
and averaging to 0.5 threw away the only interesting fact available. A store
that keeps only the number reports "about even" for both.

Nothing here resolves anything. The cases where two trusted sources disagree
are precisely the cases where the system's own model is wrong, and quietly
picking a winner hides the discovery.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from friday_core.epistemics.beliefs import Belief, Direction, Evidence  # noqa: E402
from friday_core.epistemics.contradictions import (  # noqa: E402
    Contradiction, ContradictionKind, ContradictionManager)


def _belief(claim, probability=0.5, source="", evidence=()) -> Belief:
    belief = Belief(claim=claim, probability=probability, source=source)
    for item in evidence:
        belief.attach(item)
    return belief


def _says(source, direction, reliability=0.95, summary=None) -> Evidence:
    return Evidence(summary or f"{source} reported", source, direction,
                    source_reliability=reliability)


# ── the acceptance criterion ────────────────────────────────────────────────

def test_contradictory_observations_produce_a_record_not_a_coin_flip():
    """Two trusted instruments, opposite answers, one claim."""
    manager = ContradictionManager()
    belief = _belief("backend_healthy", 0.5, evidence=[
        _says("health_tool", Direction.SUPPORTS),
        _says("container_probe", Direction.CONTRADICTS)])

    found = manager.scan([belief])

    assert len(found) == 1
    assert found[0].kind is ContradictionKind.SOURCES_DISAGREE
    assert found[0].open is True


def test_the_record_names_both_sides():
    """"Something disagrees" is not actionable. Which instruments is."""
    manager = ContradictionManager()
    belief = _belief("backend_healthy", 0.5, evidence=[
        _says("health_tool", Direction.SUPPORTS),
        _says("container_probe", Direction.CONTRADICTS)])

    contradiction = manager.scan([belief])[0]

    assert set(contradiction.sources) == {"health_tool", "container_probe"}
    assert "health_tool" in contradiction.summary
    assert "container_probe" in contradiction.summary
    assert len(contradiction.evidence_ids) == 2


def test_nothing_is_resolved_by_detecting_it():
    """Picking a winner is exactly what the criterion forbids."""
    manager = ContradictionManager()
    belief = _belief("backend_healthy", 0.5, evidence=[
        _says("health_tool", Direction.SUPPORTS),
        _says("container_probe", Direction.CONTRADICTS)])

    manager.scan([belief])

    assert belief.probability == 0.5          # untouched
    assert manager.open_contradictions()


# ── the distinction a probability cannot carry ──────────────────────────────

def test_a_disputed_half_is_distinguishable_from_an_ignorant_half():
    """The whole point of the module. Same number, different world."""
    manager = ContradictionManager()
    ignorant = _belief("nobody_looked", 0.5, evidence=[
        _says("guess", Direction.SUPPORTS, reliability=0.3)])
    disputed = _belief("backend_healthy", 0.5, evidence=[
        _says("health_tool", Direction.SUPPORTS),
        _says("container_probe", Direction.CONTRADICTS)])

    manager.scan([ignorant, disputed])

    assert manager.is_disputed(disputed.id) is True
    assert manager.is_disputed(ignorant.id) is False
    assert ignorant.probability == disputed.probability


def test_two_flaky_sources_disagreeing_is_noise_not_a_discovery():
    """Both have to be worth listening to. Otherwise every unreliable probe
    pair fills the ledger."""
    manager = ContradictionManager(min_reliability=0.7)
    belief = _belief("backend_healthy", 0.5, evidence=[
        _says("flaky_a", Direction.SUPPORTS, reliability=0.3),
        _says("flaky_b", Direction.CONTRADICTS, reliability=0.4)])

    assert manager.scan([belief]) == []


def test_one_trusted_and_one_flaky_source_is_not_a_contradiction():
    manager = ContradictionManager(min_reliability=0.7)
    belief = _belief("backend_healthy", 0.5, evidence=[
        _says("health_tool", Direction.SUPPORTS, reliability=0.95),
        _says("rumour", Direction.CONTRADICTS, reliability=0.2)])

    assert manager.scan([belief]) == []


def test_agreement_is_not_a_contradiction():
    manager = ContradictionManager()
    belief = _belief("backend_healthy", 0.9, evidence=[
        _says("health_tool", Direction.SUPPORTS),
        _says("container_probe", Direction.SUPPORTS)])

    assert manager.scan([belief]) == []


# ── a source that contradicts itself ────────────────────────────────────────

def test_one_source_saying_both_things_is_a_different_problem():
    """Usually means the instrument is broken rather than the world is
    confusing, and conflating the two sends debugging to the wrong place."""
    manager = ContradictionManager()
    belief = _belief("backend_healthy", 0.5, evidence=[
        _says("health_tool", Direction.SUPPORTS),
        _says("health_tool", Direction.CONTRADICTS)])

    found = manager.scan([belief])

    assert found[0].kind is ContradictionKind.SOURCE_UNSTABLE
    assert found[0].sources == ["health_tool"]


def test_an_unstable_source_is_named_in_the_summary():
    manager = ContradictionManager()
    belief = _belief("backend_healthy", 0.5, evidence=[
        _says("health_tool", Direction.SUPPORTS),
        _says("health_tool", Direction.CONTRADICTS)])

    assert "health_tool has said both" in manager.scan([belief])[0].summary


# ── mutually exclusive claims ───────────────────────────────────────────────

def test_two_exclusive_claims_both_probable_is_a_contradiction():
    manager = ContradictionManager()
    manager.mutually_exclusive("backend_healthy", "backend_down")
    up = _belief("backend_healthy", 0.8, source="health_tool")
    down = _belief("backend_down", 0.7, source="container_probe")

    found = manager.scan([up, down])

    assert len(found) == 1
    assert found[0].kind is ContradictionKind.EXCLUSIVE
    assert set(found[0].belief_ids) == {up.id, down.id}


def test_exclusivity_is_declared_not_guessed():
    """A system that inferred it from strings would eventually decide
    "deploy_succeeded" and "deploy_finished" are opposites."""
    manager = ContradictionManager()
    up = _belief("backend_healthy", 0.8)
    down = _belief("backend_down", 0.7)

    assert manager.scan([up, down]) == []


def test_one_likely_and_one_unlikely_exclusive_claim_is_fine():
    """That is not a contradiction, that is a working belief system."""
    manager = ContradictionManager()
    manager.mutually_exclusive("backend_healthy", "backend_down")

    found = manager.scan([_belief("backend_healthy", 0.9),
                          _belief("backend_down", 0.1)])

    assert found == []


def test_an_exclusive_pair_is_reported_once_not_twice():
    manager = ContradictionManager()
    manager.mutually_exclusive("backend_healthy", "backend_down")

    found = manager.scan([_belief("backend_healthy", 0.8),
                          _belief("backend_down", 0.8)])

    assert len(found) == 1


def test_a_group_of_three_exclusive_claims_works():
    manager = ContradictionManager()
    manager.mutually_exclusive("deploy_running", "deploy_succeeded",
                               "deploy_failed")

    found = manager.scan([_belief("deploy_succeeded", 0.8),
                          _belief("deploy_failed", 0.7)])

    assert len(found) == 1


def test_declaring_a_group_of_one_does_nothing():
    manager = ContradictionManager()
    manager.mutually_exclusive("backend_healthy")

    assert manager.stats()["exclusive_groups"] == 0


# ── not drowning in duplicates ──────────────────────────────────────────────

def test_the_same_disagreement_is_not_recorded_twice():
    """Re-detecting it every scan would bury the ledger and make "how many
    open contradictions" meaningless."""
    manager = ContradictionManager()
    belief = _belief("backend_healthy", 0.5, evidence=[
        _says("health_tool", Direction.SUPPORTS),
        _says("container_probe", Direction.CONTRADICTS)])

    manager.scan([belief])
    manager.scan([belief])
    manager.scan([belief])

    assert len(manager.open_contradictions()) == 1


def test_a_new_disagreement_after_a_resolution_is_recorded_again():
    """Resolved does not mean immune. If it comes back, it comes back."""
    manager = ContradictionManager()
    belief = _belief("backend_healthy", 0.5, evidence=[
        _says("health_tool", Direction.SUPPORTS),
        _says("container_probe", Direction.CONTRADICTS)])
    first = manager.scan([belief])[0]
    manager.resolve(first.id, by="shivam", reason="the probe was misconfigured")

    found = manager.scan([belief])

    assert len(found) == 1
    assert len(manager.all_contradictions()) == 2


# ── resolving, deliberately ─────────────────────────────────────────────────

def test_resolution_is_attributed_and_explained():
    manager = ContradictionManager()
    belief = _belief("backend_healthy", 0.5, evidence=[
        _says("health_tool", Direction.SUPPORTS),
        _says("container_probe", Direction.CONTRADICTS)])
    contradiction = manager.scan([belief])[0]

    assert manager.resolve(contradiction.id, by="shivam",
                           reason="the probe was pointed at the old container")

    assert contradiction.open is False
    assert contradiction.resolved_by == "shivam"
    assert "old container" in contradiction.resolution


def test_resolving_twice_is_reported_honestly():
    manager = ContradictionManager()
    belief = _belief("x", 0.5, evidence=[
        _says("a", Direction.SUPPORTS), _says("b", Direction.CONTRADICTS)])
    contradiction = manager.scan([belief])[0]
    manager.resolve(contradiction.id, by="shivam", reason="first")

    assert manager.resolve(contradiction.id, by="someone", reason="second") is False
    assert contradiction.resolution == "first"


def test_resolving_something_unknown_is_not_an_error():
    assert ContradictionManager().resolve("con_nope", by="x", reason="y") is False


def test_there_is_no_automatic_resolution():
    """Deliberately absent. Quietly choosing a winner hides the discovery that
    the system's own model is wrong."""
    import ast

    source = (ROOT / "friday_core" / "epistemics"
              / "contradictions.py").read_text()
    names = {n.name for n in ast.walk(ast.parse(source))
             if isinstance(n, ast.FunctionDef)}

    assert "auto_resolve" not in names
    assert "resolve_automatically" not in names
    body = source[source.index("def resolve(self, contradiction_id"):]
    assert "by:" in body[:400] and "reason:" in body[:400]


# ── reading ─────────────────────────────────────────────────────────────────

def test_contradictions_are_findable_by_belief():
    manager = ContradictionManager()
    belief = _belief("x", 0.5, evidence=[
        _says("a", Direction.SUPPORTS), _says("b", Direction.CONTRADICTS)])
    manager.scan([belief])

    assert len(manager.for_belief(belief.id)) == 1
    assert manager.for_belief("bel_nope") == []


def test_a_resolved_contradiction_no_longer_disputes_the_belief():
    manager = ContradictionManager()
    belief = _belief("x", 0.5, evidence=[
        _says("a", Direction.SUPPORTS), _says("b", Direction.CONTRADICTS)])
    contradiction = manager.scan([belief])[0]

    manager.resolve(contradiction.id, by="shivam", reason="a was stale")

    assert manager.is_disputed(belief.id) is False


def test_the_record_serialises():
    manager = ContradictionManager()
    belief = _belief("x", 0.5, evidence=[
        _says("a", Direction.SUPPORTS), _says("b", Direction.CONTRADICTS)])

    payload = manager.scan([belief])[0].as_dict()

    for key in ("id", "kind", "summary", "beliefs", "evidence", "sources",
                "open"):
        assert key in payload


def test_stats_report_the_open_count():
    manager = ContradictionManager()
    belief = _belief("x", 0.5, evidence=[
        _says("a", Direction.SUPPORTS), _says("b", Direction.CONTRADICTS)])
    contradiction = manager.scan([belief])[0]

    assert manager.stats()["open"] == 1
    manager.resolve(contradiction.id, by="x", reason="y")
    assert manager.stats()["open"] == 0
    assert manager.stats()["total"] == 1


def test_scanning_nothing_is_not_an_error():
    assert ContradictionManager().scan([]) == []
