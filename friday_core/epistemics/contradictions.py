"""When the evidence disagrees, say so.

P2.1.3 of plan.exucation.md.

    Deliverable: detect mutually exclusive beliefs; surface rather than
    silently pick a winner.
    Acceptance: injecting contradictory observations produces a contradiction
    record, not a coin flip.

`5th.talk.md` §2 lists CONTRADICTIONS as one of the eight things every
important claim must carry, alongside WHAT, WHY, SOURCE, CONFIDENCE, AGE,
AUTHORITY and EXPIRY. It is the one that has no natural home in a probability:
a number can express *how sure*, and cannot express *whether the thing it is
summarising was disputed*.

**That is the failure this module exists to name.** Consider two beliefs, both
sitting at 0.5:

    A  nobody has ever checked
    B  the health tool says up, the container probe says down, and both are
       sources FRIDAY trusts at 0.95

They are the same number and completely different situations. A means "go and
find out". B means "something is wrong with your instruments, or with your
model of the system, and averaging them into 0.5 has thrown away the only
interesting fact you had". A system that only stores the number cannot tell
them apart, and will confidently report "about even" for both.

So contradictions are recorded as their own objects, and beliefs carry a
`disputed` flag that the probability cannot express.

**Nothing here resolves anything.** Picking a winner is exactly the behaviour
the acceptance criterion forbids, and the reason is not squeamishness: the
cases where two trusted sources disagree are precisely the cases where the
system's own model is wrong, and quietly choosing one hides the discovery. A
contradiction is resolved by evidence or by a person, explicitly, and the
resolution is recorded with its reason.
"""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum

from friday_core.epistemics.beliefs import Belief, Direction

#: Both sources have to be worth listening to. Two flaky probes disagreeing is
#: noise; two trusted ones disagreeing is a discovery.
DEFAULT_MIN_RELIABILITY = 0.7
#: Two mutually exclusive claims both above this cannot both be right.
DEFAULT_BOTH_LIKELY = 0.5


class ContradictionKind(str, Enum):
    #: Two claims declared mutually exclusive are both probable.
    EXCLUSIVE = "exclusive"
    #: One claim, two trusted sources, opposite directions.
    SOURCES_DISAGREE = "sources_disagree"
    #: One source contradicting itself about the same claim. Usually means the
    #: source is broken rather than the world is confusing, and that is worth
    #: distinguishing from two sources disagreeing.
    SOURCE_UNSTABLE = "source_unstable"


@dataclass
class Contradiction:
    """A disagreement, recorded rather than resolved."""

    kind: ContradictionKind
    summary: str
    belief_ids: list[str] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    id: str = field(default_factory=lambda: f"con_{uuid.uuid4().hex[:10]}")
    detected_at: float = field(default_factory=time.time)
    resolved_at: float | None = None
    resolved_by: str = ""
    resolution: str = ""

    @property
    def open(self) -> bool:
        return self.resolved_at is None

    def resolve(self, by: str, reason: str) -> bool:
        """Close it deliberately. Returns whether this call did it."""
        if self.resolved_at is not None:
            return False
        self.resolved_at = time.time()
        self.resolved_by = by
        self.resolution = reason
        return True

    def as_dict(self) -> dict:
        return {"id": self.id, "kind": self.kind.value, "summary": self.summary,
                "beliefs": self.belief_ids, "evidence": self.evidence_ids,
                "sources": self.sources, "detected_at": self.detected_at,
                "open": self.open, "resolved_by": self.resolved_by,
                "resolution": self.resolution}


class ContradictionManager:
    """Finds disagreements and refuses to settle them."""

    def __init__(self, *, min_reliability: float = DEFAULT_MIN_RELIABILITY,
                 both_likely: float = DEFAULT_BOTH_LIKELY):
        self.min_reliability = min_reliability
        self.both_likely = both_likely
        self._lock = threading.RLock()
        self._exclusive: list[set[str]] = []
        self._records: dict[str, Contradiction] = {}

    # ── what cannot both be true ────────────────────────────────────────────
    def mutually_exclusive(self, *claims: str) -> None:
        """Declare that at most one of these claims can hold.

        Declared rather than inferred. "backend_healthy" and "backend_down"
        are obviously exclusive to a person and not to a string comparison,
        and a system that guessed at it would eventually decide that
        "deploy_succeeded" and "deploy_finished" are opposites.
        """
        group = {c for c in claims if c}
        if len(group) > 1:
            with self._lock:
                self._exclusive.append(group)

    def _exclusive_with(self, claim: str) -> set[str]:
        with self._lock:
            found: set[str] = set()
            for group in self._exclusive:
                if claim in group:
                    found |= group - {claim}
            return found

    # ── finding disagreements ───────────────────────────────────────────────
    def scan(self, beliefs: list[Belief]) -> list[Contradiction]:
        """Look for disagreements. Records new ones; never resolves any."""
        found: list[Contradiction] = []
        found.extend(self._scan_exclusive(beliefs))
        for belief in beliefs:
            found.extend(self._scan_sources(belief))
        return [c for c in found if self._remember(c)]

    def _scan_exclusive(self, beliefs: list[Belief]) -> list[Contradiction]:
        out = []
        by_claim = {b.claim: b for b in beliefs}
        seen: set[tuple[str, str]] = set()
        for belief in beliefs:
            if belief.probability < self.both_likely:
                continue
            for other_claim in self._exclusive_with(belief.claim):
                other = by_claim.get(other_claim)
                if other is None or other.probability < self.both_likely:
                    continue
                pair = tuple(sorted((belief.claim, other_claim)))
                if pair in seen:
                    continue
                seen.add(pair)
                out.append(Contradiction(
                    kind=ContradictionKind.EXCLUSIVE,
                    summary=(f"{belief.claim} ({belief.probability:.2f}) and "
                             f"{other_claim} ({other.probability:.2f}) cannot "
                             f"both be true"),
                    belief_ids=[belief.id, other.id],
                    sources=sorted({belief.source, other.source} - {""})))
        return out

    def _scan_sources(self, belief: Belief) -> list[Contradiction]:
        """Trusted sources pointing opposite ways about one claim.

        The subtle case, and the one a probability cannot express: a belief at
        0.5 because two reliable instruments disagree is not the same object
        as a belief at 0.5 because nobody looked.
        """
        trusted = [e for e in belief.evidence
                   if e.source_reliability >= self.min_reliability]
        for_it = [e for e in trusted if e.direction is Direction.SUPPORTS]
        against = [e for e in trusted if e.direction is Direction.CONTRADICTS]
        if not for_it or not against:
            return []

        sources_for = {e.source for e in for_it}
        sources_against = {e.source for e in against}
        overlap = sources_for & sources_against
        if overlap and sources_for == sources_against and len(sources_for) == 1:
            source = next(iter(overlap))
            return [Contradiction(
                kind=ContradictionKind.SOURCE_UNSTABLE,
                summary=(f"{source} has said both that {belief.claim} is and "
                         f"is not the case"),
                belief_ids=[belief.id],
                evidence_ids=[e.id for e in for_it + against],
                sources=[source])]

        return [Contradiction(
            kind=ContradictionKind.SOURCES_DISAGREE,
            summary=(f"{', '.join(sorted(sources_for))} say {belief.claim}; "
                     f"{', '.join(sorted(sources_against))} say otherwise"),
            belief_ids=[belief.id],
            evidence_ids=[e.id for e in for_it + against],
            sources=sorted(sources_for | sources_against))]

    def _remember(self, contradiction: Contradiction) -> bool:
        """Store a contradiction unless the same open one already exists.

        Re-detecting the same disagreement every scan would bury the ledger in
        duplicates and make "how many open contradictions" meaningless.
        """
        signature = (contradiction.kind, tuple(sorted(contradiction.belief_ids)),
                     tuple(sorted(contradiction.evidence_ids)))
        with self._lock:
            for existing in self._records.values():
                if not existing.open:
                    continue
                if (existing.kind, tuple(sorted(existing.belief_ids)),
                        tuple(sorted(existing.evidence_ids))) == signature:
                    return False
            self._records[contradiction.id] = contradiction
            return True

    # ── reading ─────────────────────────────────────────────────────────────
    def open_contradictions(self) -> list[Contradiction]:
        with self._lock:
            return [c for c in self._records.values() if c.open]

    def all_contradictions(self) -> list[Contradiction]:
        with self._lock:
            return list(self._records.values())

    def for_belief(self, belief_id: str) -> list[Contradiction]:
        with self._lock:
            return [c for c in self._records.values() if belief_id in c.belief_ids]

    def is_disputed(self, belief_id: str) -> bool:
        """Whether this belief's number is hiding a disagreement.

        The flag a probability cannot carry: 0.5 from two trusted instruments
        flatly disagreeing is a different state from 0.5 from having never
        looked, and only one of them means "something is wrong with your
        instruments or your model".
        """
        return any(c.open for c in self.for_belief(belief_id))

    # ── settling one, deliberately ──────────────────────────────────────────
    def resolve(self, contradiction_id: str, *, by: str, reason: str) -> bool:
        """Close a contradiction, with an attributed reason.

        There is deliberately no automatic version. The cases where two
        trusted sources disagree are precisely the cases where the system's
        own model is wrong, and quietly choosing a winner hides the discovery.
        """
        with self._lock:
            contradiction = self._records.get(contradiction_id)
            if contradiction is None:
                return False
            return contradiction.resolve(by, reason)

    def stats(self) -> dict:
        with self._lock:
            return {"total": len(self._records),
                    "open": len([c for c in self._records.values() if c.open]),
                    "exclusive_groups": len(self._exclusive)}
