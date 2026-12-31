"""P2.1.1 — beliefs, not memories.

Acceptance criterion from plan.exucation.md:

    the worked Redis example round-trips; a contradicting observation moves
    P(redis_unhealthy) from 0.61 toward 0.19 by an explicit, tested update
    rule.

`5th.talk.md` §1 states the problem:

    Today most agents effectively store: "Redis is broken." But reality may
    have been: "Redis connection failed once." Those aren't equivalent.

    Most assistants are very good at remembering. A super brain must be good
    at UNBELIEVING.

So the tests that matter are not about storing. They are about what happens
when the next observation disagrees — and about the property that makes it a
belief rather than a confidence score: the mass a falling claim loses goes to
its RIVALS, so when "redis is unhealthy" drops, "transient network failure"
rises to take its place.

DECISION-5 is settled in the plan: the simple rule now, Bayesian with
per-source likelihoods once Phase 4 measures reliabilities instead of them
being asserted.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from friday_core.epistemics.beliefs import (  # noqa: E402
    CEILING, DEFAULT_WEIGHT, FLOOR, Alternative, Belief, Direction, Evidence,
    from_dict)


def _redis_belief() -> Belief:
    """§1's worked example, verbatim."""
    return Belief(
        claim="redis_unhealthy",
        probability=0.61,
        alternatives=[Alternative("network_transient_failure", 0.29),
                      Alternative("backend_dns_issue", 0.10)],
        evidence=[Evidence("connection timeout at 01:12", "redis_health_tool",
                           Direction.SUPPORTS, source_reliability=0.98)],
        source="redis_health_tool",
        source_reliability=0.98,
    )


def _health_check_succeeded() -> Evidence:
    return Evidence("health check succeeded", "redis_health_tool",
                    Direction.CONTRADICTS, source_reliability=0.98)


# ── the acceptance criterion ────────────────────────────────────────────────

def test_a_successful_check_moves_the_belief_from_061_to_019():
    """The literal number in §1."""
    belief = _redis_belief()

    probability = belief.observe(_health_check_succeeded())

    assert round(probability, 2) == 0.19


def test_the_worked_example_round_trips():
    belief = _redis_belief()

    payload = belief.as_dict()
    restored = from_dict(payload)

    assert restored.claim == "redis_unhealthy"
    assert restored.probability == belief.probability
    assert [a.claim for a in restored.alternatives] == [
        "network_transient_failure", "backend_dns_issue"]
    assert restored.source_reliability == 0.98


def test_the_serialised_shape_is_the_one_the_spec_gives():
    payload = _redis_belief().as_dict()

    for key in ("belief", "probability", "alternatives", "evidence", "source",
                "source_reliability", "last_verified", "expires_at"):
        assert key in payload, f"§1's `{key}` is missing"
    assert payload["alternatives"][0] == {"belief": "network_transient_failure",
                                          "probability": 0.29}


# ── unbelieving is the point ────────────────────────────────────────────────

def test_the_mass_goes_to_the_rivals_rather_than_evaporating():
    """A rule that only lowered one number would be a confidence score. §1's
    whole argument is that the alternatives are kept."""
    belief = _redis_belief()

    belief.observe(_health_check_succeeded())

    total = belief.probability + sum(a.probability for a in belief.alternatives)
    assert round(total, 6) == 1.0


def test_the_more_plausible_rival_gains_more():
    """An explanation that was already plausible gains more than one barely on
    the list."""
    belief = _redis_belief()

    belief.observe(_health_check_succeeded())

    transient, dns = belief.alternatives
    assert transient.probability > dns.probability
    assert transient.probability > 0.29        # it rose
    assert dns.probability > 0.10


def test_she_changes_her_mind():
    """The moment a rival overtakes the claim it was filed under is exactly
    when a system that stored a sentence would still be repeating it."""
    belief = _redis_belief()
    assert belief.leading == "redis_unhealthy"

    belief.observe(_health_check_succeeded())

    assert belief.leading == "network_transient_failure"
    assert belief.changed_mind is True


def test_a_belief_with_no_rivals_simply_weakens():
    """Nothing to hand the mass to. It leaves."""
    belief = Belief(claim="the printer is jammed", probability=0.8)

    belief.observe(Evidence("printed fine", "printer", Direction.CONTRADICTS))

    assert belief.probability < 0.8
    assert belief.alternatives == []


def test_repeated_contradiction_drives_a_belief_down_but_never_to_zero():
    """Certainty is not representable in either direction."""
    belief = _redis_belief()

    for _ in range(20):
        belief.observe(_health_check_succeeded())

    assert belief.probability > 0
    assert belief.probability < 0.01


def test_supporting_evidence_raises_it():
    belief = _redis_belief()

    belief.observe(Evidence("second timeout", "redis_health_tool",
                            Direction.SUPPORTS, source_reliability=0.98))

    assert belief.probability > 0.61


def test_a_belief_never_reaches_certainty():
    """A belief at exactly 1.0 can never be revised by any amount of contrary
    evidence — the self-reinforcing error this module exists to prevent."""
    belief = Belief(claim="the sky is blue", probability=0.9)

    for _ in range(50):
        belief.observe(Evidence("looked up", "eyes", Direction.SUPPORTS))

    assert belief.probability <= CEILING
    assert belief.probability < 1.0
    # ...and it is still revisable
    before = belief.probability
    belief.observe(Evidence("it is night", "eyes", Direction.CONTRADICTS))
    assert belief.probability < before


# ── the rule is explicit ────────────────────────────────────────────────────

def test_an_unreliable_source_moves_a_belief_less():
    reliable = Belief(claim="x", probability=0.6)
    hearsay = Belief(claim="x", probability=0.6)

    reliable.observe(Evidence("check", "tool", Direction.CONTRADICTS,
                              source_reliability=0.98))
    hearsay.observe(Evidence("someone said", "chat", Direction.CONTRADICTS,
                             source_reliability=0.2))

    assert reliable.probability < hearsay.probability


def test_a_weaker_observation_moves_a_belief_less():
    direct = Belief(claim="x", probability=0.6)
    indirect = Belief(claim="x", probability=0.6)

    direct.observe(Evidence("checked", "tool", Direction.CONTRADICTS, weight=1.0))
    indirect.observe(Evidence("inferred", "tool", Direction.CONTRADICTS,
                              weight=0.2))

    assert direct.probability < indirect.probability


def test_the_default_weight_is_the_one_the_worked_example_pins():
    """Fitted to §1's single datapoint, and said so in the module rather than
    presented as derived."""
    assert DEFAULT_WEIGHT == 0.7
    assert round(0.61 * (1 - 0.98 * DEFAULT_WEIGHT), 2) == 0.19


def test_evidence_strength_is_reliability_times_weight():
    evidence = Evidence("x", "tool", Direction.CONTRADICTS,
                        weight=0.5, source_reliability=0.8)

    assert round(evidence.strength, 4) == 0.4


# ── looking and learning nothing ────────────────────────────────────────────

def test_a_neutral_observation_does_not_move_the_belief():
    belief = _redis_belief()

    probability = belief.observe(
        Evidence("check timed out, inconclusive", "redis_health_tool",
                 Direction.NEUTRAL))

    assert probability == 0.61


def test_a_neutral_observation_is_still_recorded():
    """"We checked and it was inconclusive" is a different state from "we
    never checked", and only one of them justifies checking again."""
    belief = _redis_belief()

    belief.observe(Evidence("inconclusive", "tool", Direction.NEUTRAL))

    assert len(belief.evidence) == 2


def test_observing_updates_when_it_was_last_verified():
    belief = _redis_belief()
    belief.last_verified = 0.0

    belief.observe(_health_check_succeeded())

    assert belief.seconds_since_verified < 5


# ── evidence is what happened ───────────────────────────────────────────────

def test_evidence_is_immutable():
    """It is a record of an observation, not a working value."""
    evidence = Evidence("connection timeout", "redis_health_tool")

    with pytest.raises(Exception):
        evidence.summary = "actually it was fine"


def test_evidence_can_be_enumerated_by_direction():
    belief = _redis_belief()
    belief.observe(_health_check_succeeded())

    assert len(belief.supporting()) == 1
    assert len(belief.contradicting()) == 1


def test_every_observation_is_kept():
    """The evidence list is the audit trail for why the number is what it
    is."""
    belief = _redis_belief()
    for _ in range(5):
        belief.observe(_health_check_succeeded())

    assert len(belief.evidence) == 6
    assert len({e.id for e in belief.evidence}) == 6


# ── expiry ──────────────────────────────────────────────────────────────────

def test_a_belief_expires():
    """Most observations about a running system are true for minutes, not
    forever."""
    belief = Belief(claim="backend is healthy", expires_at=time.time() - 1)

    assert belief.is_stale() is True


def test_a_fresh_belief_is_not_stale():
    belief = Belief(claim="backend is healthy", expires_at=time.time() + 60)

    assert belief.is_stale() is False


def test_a_belief_with_no_expiry_never_goes_stale():
    assert Belief(claim="his name is shivam").is_stale() is False


def test_staleness_is_checkable_at_a_given_time():
    belief = Belief(claim="x", expires_at=1000.0)

    assert belief.is_stale(now=999.0) is False
    assert belief.is_stale(now=1001.0) is True


# ── corrupt records ─────────────────────────────────────────────────────────

def test_a_payload_with_no_claim_is_rejected():
    """A belief with no claim is not a weak belief, it is a corrupt record,
    and treating it as the former is how a store fills with confident
    nonsense."""
    assert from_dict({"probability": 0.9}) is None
    assert from_dict({}) is None
    assert from_dict(None) is None
    assert from_dict("redis is broken") is None


def test_an_out_of_range_probability_is_clamped_rather_than_trusted():
    belief = from_dict({"belief": "x", "probability": 1.0})

    assert belief.probability <= CEILING


def test_malformed_alternatives_are_dropped_not_guessed():
    belief = from_dict({"belief": "x", "alternatives": [
        {"belief": "y", "probability": 0.2}, {"probability": 0.3}, "z"]})

    assert [a.claim for a in belief.alternatives] == ["y"]
