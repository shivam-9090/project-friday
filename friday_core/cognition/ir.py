"""Subsystems talk in types, not in English.

P2.3.1 of plan.exucation.md, implementing `5th.talk.md` §4.

    Most multi-agent systems do:

        Agent A: "Hello Agent B, I believe Docker may..."

    Thousands of wasted tokens describing structured facts in English.

The alternative §4 asks for is a compiler's intermediate representation. A
belief update is a record with an entity, a property, a value, a confidence
and evidence ids — not a sentence about one. It costs no tokens, cannot be
misparsed, cannot hallucinate a field it does not have, and does not need a
model to read.

**The failure this prevents is subtler than token cost.** English between
subsystems is lossy in a specific and dangerous way: it drops exactly the
fields Phase 2 spent its whole time establishing. "I think redis might be
unhealthy" has no confidence, no evidence ids, no origin, no expiry. Round-trip
a belief through a sentence and you get back an assertion — which is precisely
the vault-contamination shape, arriving from inside the system instead of from
a file.

So the rule is: **structure by default, language only where the ambiguity is
real.** Deciding whether "sort it out" means the deploy or the mailbox needs a
model. Recording that redis health moved to DEGRADED at 0.87 does not, and
paying a model call for it buys nothing but a chance to get it wrong.

Events are frozen. An IR record is a message that was sent, not a working
value, and a mutable one lets a subscriber edit what a publisher said.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from typing import Any


class EventType(str, Enum):
    """The vocabulary. Closed on purpose.

    A subsystem that needs a type not on this list is describing something the
    architecture has no opinion about yet, and the right response is to add it
    here deliberately — not to smuggle it through as a string, which is how an
    IR degrades back into English one field at a time.
    """

    #: A belief's probability moved. Carries what moved it.
    BELIEF_UPDATE = "BELIEF_UPDATE"
    #: Something was observed. The raw input to a belief update.
    OBSERVATION = "OBSERVATION"
    #: Two things that cannot both be true are both believed.
    CONTRADICTION = "CONTRADICTION"
    #: Something FRIDAY could pursue. A proposal, not a decision (L3).
    CANDIDATE_GOAL = "CANDIDATE_GOAL"
    #: What an action is expected to produce, before doing it.
    PREDICTION = "PREDICTION"
    #: What actually happened after one. Scored against the prediction.
    OUTCOME = "OUTCOME"
    #: A capability was invoked.
    ACTION = "ACTION"
    #: Something went wrong, classified.
    FAILURE = "FAILURE"
    #: An internal metric crossed a threshold worth telling someone about.
    SIGNAL = "SIGNAL"


class RiskLevel(str, Enum):
    """The kernel's existing risk vocabulary, reused rather than reinvented.

    A second risk scale would eventually disagree with the first, and the one
    that disagrees is always the one in the path of the dangerous action.
    """

    R0 = "R0"
    R1 = "R1"
    R2 = "R2"
    R3 = "R3"


#: Fields each type must carry to be meaningful. Enforced, because an event
#: type whose required fields are optional is a string with extra steps.
REQUIRED: dict[EventType, tuple[str, ...]] = {
    EventType.BELIEF_UPDATE: ("entity", "property", "value", "confidence"),
    EventType.OBSERVATION: ("entity", "value", "source"),
    EventType.CONTRADICTION: ("entity", "detail"),
    EventType.CANDIDATE_GOAL: ("goal", "priority"),
    EventType.PREDICTION: ("action", "predicted_state", "probability"),
    EventType.OUTCOME: ("action", "actual_state"),
    EventType.ACTION: ("action",),
    EventType.FAILURE: ("code", "detail"),
    EventType.SIGNAL: ("entity", "property", "value"),
}

#: Fields that are probabilities and must be in [0, 1]. A confidence of 3.2 is
#: not a strong opinion, it is a bug, and letting it through means every
#: consumer has to defend itself against one.
_PROBABILITIES = ("confidence", "probability", "priority", "expected_value",
                  "risk_score")


class InvalidEvent(ValueError):
    """Raised when an event cannot mean what it claims to mean."""


@dataclass(frozen=True)
class Event:
    """One cognitive event.

    Frozen: this is a message that was sent, not a working value. A mutable
    event lets a subscriber edit what a publisher said, and then the two
    subsystems disagree about what happened with no record of the divergence.
    """

    type: EventType
    #: What this is about — "service.redis", "deploy.backend", "user.shivam".
    #: Dotted so a consumer can subscribe to a prefix without parsing English.
    entity: str = ""
    property: str = ""
    value: Any = None

    confidence: float | None = None
    probability: float | None = None
    priority: float | None = None
    expected_value: float | None = None

    goal: str = ""
    action: str = ""
    predicted_state: Any = None
    actual_state: Any = None
    code: str = ""
    detail: str = ""
    source: str = ""
    risk: RiskLevel | None = None
    deadline: float | None = None

    #: What this rests on. The link back to the evidence graph, and the reason
    #: an IR event is not just a tidier sentence.
    evidence_ids: tuple[str, ...] = ()
    #: The event this one was caused by. Turns a stream into a chain.
    caused_by: str = ""
    #: The trace this happened inside (Phase 0).
    trace_id: str = ""

    id: str = field(default_factory=lambda: f"fc_{uuid.uuid4().hex[:12]}")
    at: float = field(default_factory=time.time)

    # ── validity ────────────────────────────────────────────────────────────
    def missing(self) -> list[str]:
        """Required fields this event does not carry."""
        return [name for name in REQUIRED.get(self.type, ())
                if _empty(getattr(self, name, None))]

    def out_of_range(self) -> list[str]:
        return [name for name in _PROBABILITIES
                if (v := getattr(self, name, None)) is not None
                and not 0.0 <= float(v) <= 1.0]

    # A method, not a @property — `property` is a FIELD on this dataclass
    # (§4's JSON names it), so by this point in the class body the name refers
    # to a string and the decorator raises "'str' object is not callable". The
    # wire format wins over the convenience; renaming the field to suit
    # Python would mean the IR on the wire no longer matches the spec.
    def is_valid(self) -> bool:
        return not self.missing() and not self.out_of_range()

    # ── chaining ────────────────────────────────────────────────────────────
    def because_of(self, other: "Event") -> "Event":
        """A copy caused by `other`, inheriting its trace.

        Returns a new event rather than mutating: the chain is a record of
        what led to what, and a link that can be rewritten is not a record.
        """
        return replace(self, caused_by=other.id,
                       trace_id=self.trace_id or other.trace_id)

    # ── the wire ────────────────────────────────────────────────────────────
    def as_dict(self) -> dict:
        payload = {k: v for k, v in asdict(self).items()
                   if v is not None and v != "" and v != ()}
        payload["type"] = self.type.value
        if self.risk is not None:
            payload["risk"] = self.risk.value
        if self.evidence_ids:
            payload["evidence_ids"] = list(self.evidence_ids)
        return payload

    def to_json(self) -> str:
        return json.dumps(self.as_dict(), sort_keys=True, default=str)


def validate(event: Event) -> Event:
    """Return the event, or raise with what is wrong with it.

    Validation is a separate step from construction so an incomplete event can
    be built up and checked at the boundary, rather than every partial
    assignment raising. The boundary is the bus.
    """
    missing = event.missing()
    if missing:
        raise InvalidEvent(
            f"{event.type.value} without {', '.join(missing)} — the required "
            f"fields are what make it more than a sentence")
    bad = event.out_of_range()
    if bad:
        raise InvalidEvent(
            f"{event.type.value} has {', '.join(bad)} outside [0, 1] — a "
            f"confidence above one is a bug, not a strong opinion")
    return event


def encode(event: Event) -> str:
    return validate(event).to_json()


def decode(payload) -> Event:
    """Rebuild an event from the wire. Raises rather than guessing.

    A decoder that fills in defaults for a corrupt message produces a valid
    object that means something nobody sent, which is worse than a message
    that fails loudly at the boundary.
    """
    if isinstance(payload, (str, bytes)):
        try:
            payload = json.loads(payload)
        except Exception as exc:  # noqa: BLE001
            raise InvalidEvent(f"not valid json: {exc}") from exc
    if not isinstance(payload, dict):
        raise InvalidEvent("an event must be an object")

    raw_type = payload.get("type")
    try:
        event_type = EventType(raw_type)
    except ValueError as exc:
        raise InvalidEvent(
            f"unknown event type {raw_type!r} — the vocabulary is closed, and "
            f"a new type is added deliberately rather than smuggled through "
            f"as a string") from exc

    known = {f for f in Event.__dataclass_fields__}
    fields = {k: v for k, v in payload.items() if k in known and k != "type"}
    if "risk" in fields and fields["risk"] is not None:
        fields["risk"] = RiskLevel(fields["risk"])
    if "evidence_ids" in fields:
        fields["evidence_ids"] = tuple(fields["evidence_ids"] or ())
    return validate(Event(type=event_type, **fields))


def _empty(value) -> bool:
    return value is None or value == "" or value == ()


# ── constructors for the shapes §4 shows ────────────────────────────────────

def belief_update(entity: str, property: str, value, confidence: float,
                  evidence_ids=(), **kw) -> Event:
    return Event(type=EventType.BELIEF_UPDATE, entity=entity, property=property,
                 value=value, confidence=confidence,
                 evidence_ids=tuple(evidence_ids), **kw)


def candidate_goal(goal: str, priority: float, *, expected_value=None,
                   risk: RiskLevel | None = None, deadline=None, **kw) -> Event:
    return Event(type=EventType.CANDIDATE_GOAL, goal=goal, priority=priority,
                 expected_value=expected_value, risk=risk, deadline=deadline,
                 **kw)


def prediction(action: str, predicted_state, probability: float, **kw) -> Event:
    return Event(type=EventType.PREDICTION, action=action,
                 predicted_state=predicted_state, probability=probability, **kw)


def observation(entity: str, value, source: str, **kw) -> Event:
    return Event(type=EventType.OBSERVATION, entity=entity, value=value,
                 source=source, **kw)
