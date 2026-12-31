"""Beliefs, not memories.

P2.1.1 of plan.exucation.md, implementing `5th.talk.md` §1.

    Today most agents effectively store: "Redis is broken." But reality may
    have been: "Redis connection failed once." Those aren't equivalent.

That gap is the whole of this module. A memory is a sentence that is true
forever once written; a belief is a claim with a probability, a set of rival
explanations, the evidence that moved it, and a date after which it should not
be trusted. The BeliefMem result §1 cites is that collapsing partial
observations into permanent conclusions creates self-reinforcing errors —
which is not an abstract risk here. This project has already watched a
transient failure become a settled fact that shaped every later answer.

**Most assistants are very good at remembering. A super brain must be good at
UNBELIEVING.** So the interesting operation is not `store()`, it is what
happens when the next observation disagrees.

## The update rule (DECISION-5)

The plan settles this: start with a simple, debuggable rule, keep the
interface stable, and revisit once Phase 4's prediction ledger provides
calibrated source reliabilities. A Bayesian update with per-source likelihood
ratios is more principled and is exactly what the missing calibration data is
needed for — with reliabilities invented by hand, its confidence is
unearned. This rule is deliberately the boring one:

    strength      = source_reliability * evidence_weight
    contradicted  P' = P * (1 - strength)
    supported     P' = P + (1 - P) * strength

and the mass that a belief loses is redistributed across its ALTERNATIVES in
proportion to their current probabilities, rather than evaporating. That is
the part that matters: §1's point is that rival explanations are kept, so when
"redis is unhealthy" falls, "transient network failure" must rise. A rule that
merely lowered one number would be a confidence score, not a belief.

The worked example in §1 pins the constant. One clean contradicting check from
a source with reliability 0.98 takes P(redis_unhealthy) from 0.61 to 0.19,
which is `DEFAULT_WEIGHT = 0.7`: a single direct observation removes roughly
two thirds of a belief's mass, and it takes several to drive one to the floor.
That number is fitted to the one worked datapoint the spec provides, and it is
stated here rather than presented as derived.

**Nothing is ever certain.** Probabilities are clamped away from 0 and 1: a
belief at exactly 1.0 can never be revised by any amount of contrary evidence,
which is the self-reinforcing error the whole module exists to prevent.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum

#: How much of a belief one direct observation moves, before reliability. See
#: the module docstring: fitted to §1's worked example, not derived.
DEFAULT_WEIGHT = 0.7

#: Certainty is not representable on purpose. A belief at 1.0 cannot be
#: revised by any amount of contrary evidence.
FLOOR = 0.001
CEILING = 0.999


class Authority(str, Enum):
    """Where a claim gets its standing (`5th.talk.md` §2's AUTHORITY).

    A SEPARATE DIMENSION FROM CONFIDENCE, and the reason §2 lists both. An
    inference at 0.99 is not better evidence than a direct observation at
    0.80 — it is a different KIND of thing, and collapsing the two into one
    number is how a guess with a high score starts outranking a measurement.

    §2's own two examples make the point: "production backend is healthy" at
    0.992 from container checks, and "Shivam probably wants to continue mobile
    work" at 0.78 from his last project and the time he arrived. Both useful.
    Only one of them is a fact.
    """

    #: A tool looked and reported what it saw.
    OBSERVATION = "system_observation"
    #: The user said so. Authoritative about intent and preference; not about
    #: whether the container is running.
    USER_STATEMENT = "user_statement"
    #: Something outside FRIDAY said so — an API, a web page, another agent.
    EXTERNAL = "external"
    #: Derived from other claims. Only ever as good as what it derived from.
    INFERENCE = "inference"
    #: The model asserted it with nothing behind it. The weakest thing here,
    #: and the one most likely to sound the most confident.
    MODEL = "model_assertion"


#: Strongest first. Used to answer "what is this claim really resting on?",
#: which is a different question from "how sure are we?".
AUTHORITY_ORDER = (Authority.OBSERVATION, Authority.USER_STATEMENT,
                   Authority.EXTERNAL, Authority.INFERENCE, Authority.MODEL)


def weakest_authority(authorities) -> Authority:
    """The lowest standing in a chain.

    Authority propagates DOWNWARD and never upward: an inference drawn from a
    direct observation is still an inference, and a chain is only as
    authoritative as its weakest link. The opposite rule — taking the
    strongest — would let one measurement launder any amount of guessing
    attached to it.
    """
    ranked = [a for a in AUTHORITY_ORDER if a in set(authorities or ())]
    return ranked[-1] if ranked else Authority.MODEL


class Direction(str, Enum):
    SUPPORTS = "supports"
    CONTRADICTS = "contradicts"
    #: Observed, relevant, and does not move this claim either way. Recorded
    #: because "we looked and learned nothing" is itself worth knowing.
    NEUTRAL = "neutral"


@dataclass(frozen=True)
class Evidence:
    """One observation. Immutable — evidence is what happened."""

    summary: str
    source: str
    direction: Direction = Direction.SUPPORTS
    #: How much this observation is worth relative to a direct check.
    weight: float = DEFAULT_WEIGHT
    #: How much this source is trusted. Phase 4's prediction ledger is what
    #: will eventually MEASURE this instead of it being asserted.
    source_reliability: float = 0.9
    id: str = field(default_factory=lambda: f"ev_{uuid.uuid4().hex[:10]}")
    observed_at: float = field(default_factory=time.time)
    #: When this observation stops counting. An "it responded" from three days
    #: ago should not still be holding a belief about a running service up.
    expires_at: float | None = None
    #: Where this observation gets its standing (§2's AUTHORITY).
    authority: Authority = Authority.OBSERVATION

    def is_stale(self, now: float | None = None) -> bool:
        if self.expires_at is None:
            return False
        return (now if now is not None else time.time()) >= self.expires_at

    @property
    def strength(self) -> float:
        """How far this observation moves a belief, in [0, 1)."""
        return _clamp(self.source_reliability * self.weight, 0.0, CEILING)

    def as_dict(self) -> dict:
        return {"id": self.id, "summary": self.summary, "source": self.source,
                "direction": self.direction.value, "weight": self.weight,
                "source_reliability": self.source_reliability,
                "observed_at": self.observed_at,
                "expires_at": self.expires_at,
                "authority": self.authority.value}


@dataclass
class Alternative:
    """A rival explanation for the same observations."""

    claim: str
    probability: float

    def as_dict(self) -> dict:
        return {"belief": self.claim, "probability": round(self.probability, 4)}


@dataclass
class Belief:
    """One claim, its rivals, and the evidence that moved it."""

    claim: str
    probability: float = 0.5
    alternatives: list[Alternative] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    source: str = ""
    source_reliability: float = 0.9
    id: str = field(default_factory=lambda: f"bel_{uuid.uuid4().hex[:10]}")
    created_at: float = field(default_factory=time.time)
    last_verified: float = field(default_factory=time.time)
    #: After this, the belief is stale: still recorded, no longer load-bearing.
    #: None means "no expiry", which should be rare and deliberate — most
    #: observations about a running system are true for minutes, not forever.
    expires_at: float | None = None

    #: What this belief was before any evidence was folded in. Kept so the
    #: probability can be RECOMPUTED from scratch rather than only nudged.
    #: An incremental update you cannot invert is a belief you cannot
    #: un-believe, which defeats the point of the module (P2.1.2): retracting
    #: a piece of evidence has to be able to put the number back.
    prior: float | None = None
    prior_alternatives: list[Alternative] = field(default_factory=list)
    #: Evidence that the stated probability ALREADY accounts for. A tool that
    #: reports "redis_unhealthy at 0.61, because of a timeout at 01:12" is
    #: giving both a number and its reason; folding the reason in again would
    #: count it twice. These are attached and enumerable but not replayed.
    founding: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        if self.prior is None:
            self.prior = self.probability
            self.prior_alternatives = [Alternative(a.claim, a.probability)
                                       for a in self.alternatives]

    # ── the interesting part ────────────────────────────────────────────────
    def recompute(self) -> float:
        """Replay every live piece of evidence from the prior.

        Exact rather than approximate: subtracting an update is not generally
        possible, and an approximate inverse would leave the number quietly
        wrong in a way nobody could trace. Replaying is cheap — a belief with
        hundreds of observations is a different problem.
        """
        self.probability = _clamp(self.prior, FLOOR, CEILING)
        self.alternatives = [Alternative(a.claim, a.probability)
                             for a in self.prior_alternatives]
        for evidence in list(self.evidence):
            if evidence.id not in self.founding:
                self._fold(evidence)
        return self.probability

    def attach(self, evidence: Evidence) -> None:
        """Record evidence the current probability already accounts for."""
        self.evidence.append(evidence)
        self.founding.add(evidence.id)

    def observe(self, evidence: Evidence) -> float:
        """Fold one observation in. Returns the new probability.

        Contradicting evidence takes mass OFF this claim and gives it to the
        alternatives in proportion to their current probabilities. Supporting
        evidence does the reverse. A rule that only moved one number would be
        a confidence score; keeping the rivals is what makes this a belief.
        """
        self.evidence.append(evidence)
        self.last_verified = evidence.observed_at
        return self._fold(evidence)

    def _fold(self, evidence: Evidence) -> float:
        """Apply one observation to the current numbers."""
        if evidence.direction is Direction.NEUTRAL:
            # Looked, learned nothing. The observation is still recorded — "we
            # checked and it was inconclusive" is a different state from "we
            # never checked", and only one of them justifies checking again.
            return self.probability

        before = self.probability
        strength = evidence.strength
        if evidence.direction is Direction.CONTRADICTS:
            after = before * (1 - strength)
        else:
            after = before + (1 - before) * strength

        self.probability = _clamp(after, FLOOR, CEILING)
        self._redistribute(before - self.probability)
        return self.probability

    def _redistribute(self, freed: float) -> None:
        """Move `freed` probability mass to (or from) the alternatives.

        Proportional to what they already hold: an explanation that was
        already plausible gains more than one that was barely on the list. If
        there are no alternatives the mass simply leaves — a belief with no
        rivals genuinely can only get weaker or stronger.
        """
        if not self.alternatives or abs(freed) < 1e-12:
            return
        total = sum(a.probability for a in self.alternatives)
        if total <= 0:
            share = freed / len(self.alternatives)
            for alt in self.alternatives:
                alt.probability = _clamp(alt.probability + share, 0.0, CEILING)
            return
        for alt in self.alternatives:
            alt.probability = _clamp(
                alt.probability + freed * (alt.probability / total),
                0.0, CEILING)

    # ── state ───────────────────────────────────────────────────────────────
    @property
    def age(self) -> float:
        return time.time() - self.created_at

    @property
    def seconds_since_verified(self) -> float:
        return time.time() - self.last_verified

    def is_stale(self, now: float | None = None) -> bool:
        """Past its expiry. Still recorded; no longer something to act on."""
        if self.expires_at is None:
            return False
        return (now if now is not None else time.time()) >= self.expires_at

    @property
    def authority(self) -> Authority:
        """What this claim is really resting on.

        Derived from the evidence rather than asserted, so it cannot drift
        from what actually supports the belief, and taken from the WEAKEST
        supporting link — an inference from an observation is an inference.
        """
        supporting = [e.authority for e in self.supporting()]
        if not supporting:
            # Nothing positively supports it. Whatever the number says, this
            # is not resting on anything.
            return Authority.MODEL
        return weakest_authority(supporting)

    @property
    def leading(self) -> str:
        """The most probable explanation, which is NOT always this claim.

        The moment an alternative overtakes the belief it was filed under is
        exactly when a system that stored a sentence would still be repeating
        the sentence.
        """
        best = max(self.alternatives, key=lambda a: a.probability, default=None)
        if best is not None and best.probability > self.probability:
            return best.claim
        return self.claim

    @property
    def changed_mind(self) -> bool:
        return self.leading != self.claim

    def supporting(self) -> list[Evidence]:
        return [e for e in self.evidence if e.direction is Direction.SUPPORTS]

    def contradicting(self) -> list[Evidence]:
        return [e for e in self.evidence if e.direction is Direction.CONTRADICTS]

    # ── serialisation ───────────────────────────────────────────────────────
    def as_dict(self) -> dict:
        """The shape §1 specifies, plus the id that makes it referenceable."""
        return {
            "id": self.id,
            "belief": self.claim,
            "probability": round(self.probability, 4),
            "alternatives": [a.as_dict() for a in self.alternatives],
            "evidence": [e.summary for e in self.evidence],
            "evidence_ids": [e.id for e in self.evidence],
            "source": self.source,
            "source_reliability": self.source_reliability,
            "authority": self.authority.value,
            "last_verified": self.last_verified,
            "expires_at": self.expires_at,
        }


def from_dict(payload: dict) -> Belief | None:
    """Rebuild a belief. Returns None for anything unusable rather than
    inventing a claim — a belief with no claim is not a weak belief, it is a
    corrupt record, and treating it as the former is how a store fills with
    confident nonsense."""
    if not isinstance(payload, dict) or not payload.get("belief"):
        return None
    return Belief(
        claim=str(payload["belief"]),
        probability=_clamp(float(payload.get("probability", 0.5)), FLOOR, CEILING),
        alternatives=[Alternative(str(a.get("belief")), float(a.get("probability", 0.0)))
                      for a in payload.get("alternatives") or []
                      if isinstance(a, dict) and a.get("belief")],
        source=str(payload.get("source") or ""),
        source_reliability=float(payload.get("source_reliability", 0.9)),
        id=str(payload.get("id") or f"bel_{uuid.uuid4().hex[:10]}"),
        last_verified=float(payload.get("last_verified") or time.time()),
        expires_at=(float(payload["expires_at"])
                    if payload.get("expires_at") is not None else None),
    )


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))
