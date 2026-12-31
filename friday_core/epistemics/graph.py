"""What holds a belief up, and what happens when you take it away.

P2.1.2 of plan.exucation.md.

    Acceptance: deleting or expiring evidence updates dependent belief
    confidence; no belief can exist without at least one evidence link.

`5th.talk.md` §2 asks that every important thing FRIDAY knows carries WHAT,
WHY, SOURCE, CONFIDENCE, AGE, AUTHORITY, CONTRADICTIONS and EXPIRY. The WHY is
this module: a belief that cannot say what supports it is an assertion, and an
assertion that arrived from a tool five minutes ago is indistinguishable from
one the model invented.

Two rules, and both of them constrain rather than enable.

**No belief without evidence.** Enforced at the door, not documented as a
convention. A store that lets one through acquires beliefs whose origin nobody
can reconstruct, and those are exactly the ones that survive longest — nothing
can contradict a claim with no source, because there is nothing to check.

**Retraction has to be exact.** When evidence is withdrawn or expires, the
beliefs resting on it must be recomputed from the prior, not nudged back by an
approximate inverse. Subtracting an update is not generally possible, and an
approximation would leave the number quietly wrong in a way nobody could
trace — a belief you cannot un-believe, which is precisely what §1 warns
about. So a belief replays its live evidence, and the answer is the same
number it would have had if the retracted observation had never been made.

**One observation, many beliefs.** "The container is not running" supports
`backend_down` and contradicts `deploy_succeeded` at the same time, so
evidence is shared rather than copied. That is what makes this a graph, and it
is also why retraction matters: withdrawing one observation moves several
beliefs at once, which is impossible to get right by hand.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

from friday_core.epistemics.beliefs import Belief, Direction, Evidence


class MissingEvidence(ValueError):
    """Raised when something tries to record a belief with nothing behind it."""


@dataclass
class Retraction:
    """What happened when a piece of evidence was withdrawn."""

    evidence_id: str
    reason: str
    #: (belief id, probability before, probability after)
    moved: list[tuple[str, float, float]] = field(default_factory=list)
    at: float = field(default_factory=time.time)

    @property
    def changed_anything(self) -> bool:
        return any(abs(before - after) > 1e-9 for _id, before, after in self.moved)


class EvidenceGraph:
    """Beliefs, the evidence under them, and the links between."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._beliefs: dict[str, Belief] = {}
        self._evidence: dict[str, Evidence] = {}
        #: evidence id -> belief ids resting on it
        self._supports: dict[str, set[str]] = {}
        self.retractions: list[Retraction] = []

    # ── recording ───────────────────────────────────────────────────────────
    def believe(self, claim: str, evidence: list[Evidence] | Evidence,
                **kwargs) -> Belief:
        """Record a belief. At least one piece of evidence is required.

        Not a convention — a store that lets an unsupported belief through
        acquires claims whose origin nobody can reconstruct, and those survive
        longest precisely because there is nothing to check.
        """
        items = [evidence] if isinstance(evidence, Evidence) else list(evidence or [])
        if not items:
            raise MissingEvidence(
                f"{claim!r} has nothing behind it — a belief with no evidence "
                f"is an assertion, and nothing can ever contradict it")

        belief = Belief(claim=claim, **kwargs)
        with self._lock:
            self._beliefs[belief.id] = belief
            for item in items:
                # Attached, not folded. A caller saying "redis_unhealthy at
                # 0.61, because of a timeout at 01:12" is giving a number AND
                # its reason; folding the reason in again would count the same
                # observation twice and the belief would arrive at 0.88.
                self._link(belief, item, fold=False)
        return belief

    def observe(self, belief_id: str, evidence: Evidence) -> float | None:
        """Fold one observation into an existing belief."""
        with self._lock:
            belief = self._beliefs.get(belief_id)
            if belief is None:
                return None
            self._link(belief, evidence)
            return belief.probability

    def _link(self, belief: Belief, evidence: Evidence, *, fold: bool = True) -> None:
        """Attach evidence to a belief.

        Identity is shared; DIRECTION is not. "The container is not running"
        supports `backend_down` and contradicts `deploy_succeeded` — it is one
        observation with one id, and whether it counts for or against depends
        entirely on which claim you are asking about. Sharing the whole record
        would have given both beliefs the first caller's direction, which
        showed up as a failed deploy becoming MORE likely to have succeeded.

        So the canonical observation is stored once for enumeration and
        expiry, and each belief keeps its own view of what it means.
        """
        self._evidence.setdefault(evidence.id, evidence)
        self._supports.setdefault(evidence.id, set()).add(belief.id)
        if fold:
            belief.observe(evidence)
        else:
            belief.attach(evidence)

    # ── reading ─────────────────────────────────────────────────────────────
    def belief(self, belief_id: str) -> Belief | None:
        return self._beliefs.get(belief_id)

    def beliefs(self) -> list[Belief]:
        return list(self._beliefs.values())

    def evidence_for(self, belief_id: str) -> list[Evidence]:
        """Everything a belief rests on. §2's WHY."""
        belief = self._beliefs.get(belief_id)
        return list(belief.evidence) if belief is not None else []

    def beliefs_resting_on(self, evidence_id: str) -> list[Belief]:
        """Every belief this observation holds up.

        The reason retraction cannot be done by hand: one withdrawn
        observation moves several claims at once, in different directions.
        """
        with self._lock:
            return [self._beliefs[b] for b in self._supports.get(evidence_id, set())
                    if b in self._beliefs]

    def unsupported(self) -> list[Belief]:
        """Beliefs with no live evidence left.

        Retracting the last thing holding a claim up does not adjust its
        number — it makes the claim groundless, which is a different and worse
        state. `prune` is what acts on that; this is what makes it visible.
        """
        return [b for b in self._beliefs.values() if not b.evidence]

    def prune(self) -> list[Belief]:
        """Drop every belief with nothing left behind it.

        Deliberately separate from `retract`: a belief losing its last support
        is a fact worth seeing before it disappears, and silently deleting
        beliefs inside a retraction would make "where did that go?"
        unanswerable.
        """
        with self._lock:
            groundless = self.unsupported()
            for belief in groundless:
                self.forget(belief.id)
            return groundless

    # ── taking it away ──────────────────────────────────────────────────────
    def retract(self, evidence_id: str, reason: str = "") -> Retraction:
        """Withdraw an observation and recompute everything resting on it.

        The recomputation is a full replay from each belief's prior, so the
        result is the number the belief would have had if the observation had
        never been made — not an approximate inverse that drifts.
        """
        retraction = Retraction(evidence_id=evidence_id, reason=reason)
        with self._lock:
            evidence = self._evidence.pop(evidence_id, None)
            dependents = self._supports.pop(evidence_id, set())
            if evidence is None:
                return retraction

            for belief_id in dependents:
                belief = self._beliefs.get(belief_id)
                if belief is None:
                    continue
                before = belief.probability
                belief.evidence = [e for e in belief.evidence if e.id != evidence_id]
                belief.founding.discard(evidence_id)
                belief.recompute()
                retraction.moved.append((belief_id, before, belief.probability))

            self.retractions.append(retraction)
        return retraction

    def expire(self, now: float | None = None) -> list[Retraction]:
        """Retract every observation past its own expiry.

        An "it responded" from three days ago should not still be holding up a
        belief about a running service. Expiry is retraction with a reason, so
        it goes through exactly the same recomputation — a second path here
        would be a second answer for the same question.
        """
        now = now if now is not None else time.time()
        with self._lock:
            stale = [e.id for e in self._evidence.values() if e.is_stale(now)]
        return [self.retract(eid, reason="evidence expired") for eid in stale]

    def forget(self, belief_id: str) -> bool:
        """Drop a belief entirely. Its evidence survives — the observation
        still happened, and other beliefs may rest on it."""
        with self._lock:
            belief = self._beliefs.pop(belief_id, None)
            if belief is None:
                return False
            for holders in self._supports.values():
                holders.discard(belief_id)
            return True

    # ── the shape §2 asks for ───────────────────────────────────────────────
    def why(self, belief_id: str) -> dict:
        """WHAT / WHY / SOURCE / CONFIDENCE / AGE / EXPIRY for one belief."""
        belief = self._beliefs.get(belief_id)
        if belief is None:
            return {}
        return {
            "what": belief.claim,
            "confidence": round(belief.probability, 4),
            "leading": belief.leading,
            "why": [{"summary": e.summary, "source": e.source,
                     "direction": e.direction.value,
                     "reliability": e.source_reliability}
                    for e in belief.evidence],
            "supporting": len(belief.supporting()),
            "contradicting": len(belief.contradicting()),
            "source": belief.source,
            "age_seconds": round(belief.age, 1),
            "last_verified": belief.last_verified,
            "expires_at": belief.expires_at,
            "stale": belief.is_stale(),
        }

    def stats(self) -> dict:
        return {"beliefs": len(self._beliefs), "evidence": len(self._evidence),
                "retractions": len(self.retractions),
                "unsupported": len(self.unsupported())}
