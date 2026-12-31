"""The line between what needs a model and what merely needs doing.

P2.3.3 of plan.exucation.md, implementing `5th.talk.md` §4's closing line:

    Only ambiguous parts go through language-model reasoning.

    Acceptance: measured reduction in model invocations per turn on a fixed
    replay corpus, with no regression in task success.

**The test is not difficulty.** That is the mistake worth naming, because it is
the intuitive one and it is backwards. A hard computation — correlating forty
spans to find which stage regressed — is fully determined by data the system
already holds, and a model asked to do it will produce a plausible answer with
no way to check it. An easy ambiguity — did "sort it out" mean the deploy or
the mailbox — is trivial for a person and genuinely undecidable from the data.

So the question is: **is the answer determined by what we already hold?** If
yes, compute it; a model call there buys nothing but a chance to be wrong and
a chance to be slow. If no, escalate — and escalate with the structure
attached, so the model is deciding the ambiguous part rather than
reconstructing the situation from prose.

This matters more here than in a hosted system. Every escalation is a local
GPU round trip on a machine that also runs the user's work, and this project
has already watched contention turn nine-second turns into fifty-second ones.
A model call avoided is not a rounding error.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum


class Route(str, Enum):
    #: Answerable from data already held. Compute it.
    STRUCTURED = "structured"
    #: Genuinely ambiguous. The model decides, with the structure attached.
    MODEL = "model"


@dataclass
class Routing:
    route: Route
    reason: str
    #: What made it ambiguous, when it is. Named so the escalation carries the
    #: question rather than the whole situation.
    ambiguity: str = ""

    @property
    def escalates(self) -> bool:
        return self.route is Route.MODEL


@dataclass
class Question:
    """Something a subsystem needs answered."""

    kind: str
    #: Whether the data needed to answer it is already held.
    determined: bool = False
    #: Free text from the user, when the question came from one.
    utterance: str = ""
    #: Candidate answers, when there are several and they are indistinguishable
    #: from the data.
    candidates: tuple = ()

    def __post_init__(self) -> None:
        self.candidates = tuple(self.candidates or ())


#: Kinds whose answers are arithmetic over records the system holds. Not
#: "easy" — several are more work than a model call. They are DETERMINED.
DETERMINED_KINDS = frozenset({
    "belief_update",         # a probability, from an update rule
    "contradiction_check",   # two claims and a lattice
    "authority_of",          # an origin and a table
    "risk_level",            # a tool name and a policy
    "turn_complete",         # a contour, a pause and a word list
    "tool_classification",   # a name and two lists
    "regression_detect",     # span statistics
    "expiry",                # a timestamp
    "budget_check",          # a counter and a limit
    "route_device",          # a session and a device id
})

#: Kinds that are irreducibly about meaning.
AMBIGUOUS_KINDS = frozenset({
    "intent",                # what did they actually want
    "reference",             # "it", "that one", "the other thing"
    "phrasing",              # how to say it out loud
    "summarise",             # what matters in this
    "explain",               # put a diagnosis in words
    "plan",                  # decompose a novel goal
})

#: Words whose whole job is to point at something the sentence does not name.
_REFERENTIAL = re.compile(
    r"\b(?:it|that|this|those|these|there|the other one|the same|again|"
    r"sort it out|deal with it|do that|fix it|handle it)\b", re.I)


def route(question: Question) -> Routing:
    """Decide where a question goes."""
    if question.kind in DETERMINED_KINDS:
        return Routing(Route.STRUCTURED,
                       f"{question.kind} is arithmetic over records we hold")

    if question.kind in AMBIGUOUS_KINDS:
        return Routing(Route.MODEL, f"{question.kind} is about meaning",
                       ambiguity=question.kind)

    if question.determined:
        return Routing(Route.STRUCTURED, "the data determines the answer")

    if len(question.candidates) > 1:
        return Routing(
            Route.MODEL,
            f"{len(question.candidates)} candidates the data cannot separate",
            ambiguity="which of: " + ", ".join(str(c) for c in question.candidates))

    if question.utterance and _REFERENTIAL.search(question.utterance):
        match = _REFERENTIAL.search(question.utterance)
        return Routing(Route.MODEL, "refers to something it does not name",
                       ambiguity=f"what {match.group(0)!r} points at")

    # Unknown kind, no ambiguity found, nothing says the data settles it. The
    # safe direction is the model: computing an answer we have no rule for is
    # how a system invents one.
    return Routing(Route.MODEL, "no rule covers this", ambiguity=question.kind)


@dataclass
class BoundaryStats:
    """How much language the system is actually using.

    §4's claim is that an IR cuts model calls; this is the number that says
    whether it did. Reported as a rate rather than a count because a quiet
    hour and a good boundary look identical in a count.
    """

    structured: int = 0
    escalated: int = 0
    reasons: dict = field(default_factory=dict)

    @property
    def total(self) -> int:
        return self.structured + self.escalated

    @property
    def escalation_rate(self) -> float:
        return self.escalated / self.total if self.total else 0.0

    def record(self, routing: Routing) -> Routing:
        if routing.escalates:
            self.escalated += 1
        else:
            self.structured += 1
        self.reasons[routing.reason] = self.reasons.get(routing.reason, 0) + 1
        return routing

    def as_dict(self) -> dict:
        return {"structured": self.structured, "escalated": self.escalated,
                "total": self.total,
                "escalation_rate": round(self.escalation_rate, 3),
                "reasons": dict(self.reasons)}
