"""P2.3.1 — subsystems talk in types, not in English.

Acceptance criterion from plan.exucation.md:

    the three worked JSON examples validate; round-trip through the event bus
    preserves types.

`5th.talk.md` §4:

    Most multi-agent systems do:
        Agent A: "Hello Agent B, I believe Docker may..."
    Thousands of wasted tokens describing structured facts in English.

The failure this prevents is subtler than token cost. English between
subsystems drops exactly the fields Phase 2 spent its time establishing: "I
think redis might be unhealthy" has no confidence, no evidence ids, no origin,
no expiry. Round-trip a belief through a sentence and an assertion comes back
— the vault-contamination shape, arriving from inside the system.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from friday_core.cognition import ir  # noqa: E402
from friday_core.cognition.ir import (  # noqa: E402
    Event, EventType, InvalidEvent, RiskLevel, decode, encode, validate)


# ── §4's three worked examples ──────────────────────────────────────────────

def test_the_belief_update_example_validates():
    event = ir.belief_update("service.redis", "health", "DEGRADED", 0.87,
                             evidence_ids=["ev_91", "ev_92"])

    assert validate(event) is event
    assert event.as_dict() | {"id": "x", "at": 0} == {
        "type": "BELIEF_UPDATE", "entity": "service.redis",
        "property": "health", "value": "DEGRADED", "confidence": 0.87,
        "evidence_ids": ["ev_91", "ev_92"], "id": "x", "at": 0}


def test_the_candidate_goal_example_validates():
    event = ir.candidate_goal("restore_backend", 0.78, expected_value=0.91,
                              risk=RiskLevel.R1, deadline=None)

    payload = validate(event).as_dict()

    assert payload["goal"] == "restore_backend"
    assert payload["priority"] == 0.78
    assert payload["risk"] == "R1"
    assert "deadline" not in payload      # null is absent, not a field


def test_the_prediction_example_validates():
    event = ir.prediction("restart_backend", "healthy", 0.76)

    payload = validate(event).as_dict()

    assert payload == payload | {"type": "PREDICTION",
                                 "action": "restart_backend",
                                 "predicted_state": "healthy",
                                 "probability": 0.76}


def test_round_tripping_preserves_the_type():
    for event in (ir.belief_update("service.redis", "health", "DEGRADED", 0.87),
                  ir.candidate_goal("restore_backend", 0.78),
                  ir.prediction("restart_backend", "healthy", 0.76),
                  ir.observation("service.redis", "up", "tool.docker")):
        assert decode(encode(event)).type is event.type


def test_round_tripping_preserves_the_evidence_link():
    """The link back to the graph is what makes an event more than a tidier
    sentence. Losing it in transit would be losing the point."""
    event = ir.belief_update("service.redis", "health", "DEGRADED", 0.87,
                             evidence_ids=["ev_91", "ev_92"])

    assert decode(encode(event)).evidence_ids == ("ev_91", "ev_92")


def test_round_tripping_preserves_risk_as_the_kernel_enum():
    """A second risk scale would eventually disagree with the first, and the
    one that disagrees is always the one in the path of the dangerous
    action."""
    event = ir.candidate_goal("restore_backend", 0.78, risk=RiskLevel.R2)

    assert decode(encode(event)).risk is RiskLevel.R2


# ── required fields ─────────────────────────────────────────────────────────

def test_a_belief_update_without_a_confidence_is_refused():
    """An event type whose required fields are optional is a string with extra
    steps."""
    with pytest.raises(InvalidEvent) as exc:
        validate(Event(type=EventType.BELIEF_UPDATE, entity="service.redis",
                       property="health", value="DEGRADED"))

    assert "confidence" in str(exc.value)


@pytest.mark.parametrize("event", [
    Event(type=EventType.OBSERVATION, entity="x", value="y"),          # source
    Event(type=EventType.CANDIDATE_GOAL, goal="restore"),              # priority
    Event(type=EventType.PREDICTION, action="restart", probability=0.5),
    Event(type=EventType.FAILURE, code="LLM-004"),                     # detail
])
def test_incomplete_events_are_refused(event):
    with pytest.raises(InvalidEvent):
        validate(event)


def test_the_refusal_names_the_missing_fields():
    event = Event(type=EventType.OBSERVATION, entity="x")

    assert set(event.missing()) == {"value", "source"}


def test_a_confidence_above_one_is_a_bug_not_a_strong_opinion():
    with pytest.raises(InvalidEvent) as exc:
        validate(ir.belief_update("x", "y", "z", 3.2))

    assert "outside [0, 1]" in str(exc.value)


def test_a_negative_probability_is_refused():
    with pytest.raises(InvalidEvent):
        validate(ir.prediction("restart", "healthy", -0.1))


def test_validity_can_be_checked_without_raising():
    assert ir.belief_update("x", "y", "z", 0.5).is_valid() is True
    assert Event(type=EventType.OBSERVATION).is_valid() is False


# ── the vocabulary is closed ────────────────────────────────────────────────

def test_an_unknown_type_is_refused_rather_than_carried():
    """Smuggling a type through as a string is how an IR degrades back into
    English, one field at a time."""
    with pytest.raises(InvalidEvent) as exc:
        decode('{"type": "VIBE_CHECK", "entity": "x"}')

    assert "vocabulary is closed" in str(exc.value)


def test_unknown_fields_are_dropped_rather_than_carried():
    event = decode('{"type": "OBSERVATION", "entity": "x", "value": "y", '
                   '"source": "tool", "vibes": "good"}')

    assert not hasattr(event, "vibes")


def test_malformed_json_is_refused():
    with pytest.raises(InvalidEvent):
        decode("{not json")


def test_a_non_object_is_refused():
    with pytest.raises(InvalidEvent):
        decode('["an", "array"]')


def test_a_decoder_never_fills_in_defaults_for_a_corrupt_message():
    """A valid object that means something nobody sent is worse than a message
    that fails loudly at the boundary."""
    with pytest.raises(InvalidEvent):
        decode('{"type": "BELIEF_UPDATE", "entity": "service.redis"}')


# ── events are records, not working values ──────────────────────────────────

def test_an_event_cannot_be_edited():
    """A mutable event lets a subscriber edit what a publisher said, and then
    two subsystems disagree with no record of the divergence."""
    event = ir.belief_update("service.redis", "health", "DEGRADED", 0.87)

    with pytest.raises(Exception):
        event.confidence = 0.1


def test_causation_produces_a_new_event():
    observation = ir.observation("service.redis", "timeout", "tool.docker",
                                 trace_id="tr_1")
    update = ir.belief_update("service.redis", "health", "DEGRADED", 0.87)

    caused = update.because_of(observation)

    assert caused.caused_by == observation.id
    assert caused.trace_id == "tr_1"
    assert update.caused_by == ""        # the original is untouched


def test_an_event_keeps_its_own_trace_when_it_has_one():
    a = ir.observation("x", "y", "tool", trace_id="tr_a")
    b = ir.belief_update("x", "y", "z", 0.5, trace_id="tr_b")

    assert b.because_of(a).trace_id == "tr_b"


def test_every_event_is_identifiable():
    a = ir.observation("x", "y", "tool")
    b = ir.observation("x", "y", "tool")

    assert a.id != b.id
    assert a.at > 0
