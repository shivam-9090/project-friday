"""The epistemic ledger — everything FRIDAY knows, and on what grounds.

P2.1.4 of plan.exucation.md, implementing `5th.talk.md` §2.

    Every important thing FRIDAY "knows" should contain:
    WHAT / WHY / SOURCE / CONFIDENCE / AGE / AUTHORITY / CONTRADICTIONS / EXPIRY

§2 shows two entries and then says "very different":

    FACT       Production backend is healthy
    Evidence   container health check, API /health response, database reachable
    Confidence 0.992
    Verified   42 seconds ago
    Authority  SYSTEM_OBSERVATION
    Expires    2 minutes

    FACT       Shivam probably wants to continue mobile work
    Evidence   last project, recent conversation, office arrival
    Confidence 0.78
    Authority  INFERENCE

Both are useful. Only one of them is a fact, and the difference is not the
confidence — 0.992 against 0.78 is a smaller gap than it looks, and a
sufficiently confident inference would close it entirely. The difference is
AUTHORITY, which is why §2 lists it as its own field rather than folding it
into the number.

**This view exists so the difference survives contact with the model.** GPT-OSS
is given claims as text; if that text says "backend healthy (0.99)" and "he
wants to continue mobile work (0.99)" in the same shape, it will treat them the
same way, and act on a guess as though it had checked. Rendering authority,
age, expiry and contradictions alongside the number is what stops that.

Nothing here computes anything. Every field is read from the belief, the
evidence graph or the contradiction manager, so the ledger cannot drift from
what those three actually hold.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from friday_core.epistemics.beliefs import Authority, Belief

#: How the eight fields are labelled for a human. §2's own words.
_LABELS = ("what", "why", "source", "confidence", "age", "authority",
           "contradictions", "expiry")

_AUTHORITY_LABEL = {
    Authority.OBSERVATION: "SYSTEM_OBSERVATION",
    Authority.USER_STATEMENT: "USER_STATEMENT",
    Authority.EXTERNAL: "EXTERNAL",
    Authority.INFERENCE: "INFERENCE",
    Authority.MODEL: "MODEL_ASSERTION",
}

#: What each authority means when it is being ACTED on, in one line. Handed to
#: the model so it does not have to infer the semantics of an enum name.
_AUTHORITY_MEANING = {
    Authority.OBSERVATION: "a tool looked and reported this",
    Authority.USER_STATEMENT: "he said so",
    Authority.EXTERNAL: "something outside friday said so",
    Authority.INFERENCE: "derived, not observed",
    Authority.MODEL: "asserted with nothing behind it",
}


@dataclass
class LedgerEntry:
    """One claim, in §2's eight fields."""

    what: str
    why: list[str]
    source: str
    confidence: float
    age_seconds: float
    seconds_since_verified: float
    authority: Authority
    contradictions: list[str] = field(default_factory=list)
    expires_in: float | None = None
    stale: bool = False
    disputed: bool = False
    leading: str = ""
    belief_id: str = ""

    @property
    def is_fact(self) -> bool:
        """Whether this was actually observed.

        The distinction §2 is drawing with its two examples. Deliberately
        ignores confidence: a very confident inference is still an inference.
        """
        return self.authority is Authority.OBSERVATION

    @property
    def authority_label(self) -> str:
        return _AUTHORITY_LABEL[self.authority]

    def as_dict(self) -> dict:
        return {
            "belief_id": self.belief_id,
            "what": self.what,
            "why": self.why,
            "source": self.source,
            "confidence": round(self.confidence, 4),
            "age_seconds": round(self.age_seconds, 1),
            "seconds_since_verified": round(self.seconds_since_verified, 1),
            "authority": self.authority_label,
            "authority_meaning": _AUTHORITY_MEANING[self.authority],
            "is_fact": self.is_fact,
            "contradictions": self.contradictions,
            "disputed": self.disputed,
            "expires_in": (round(self.expires_in, 1)
                           if self.expires_in is not None else None),
            "stale": self.stale,
            "leading": self.leading,
            "changed_mind": bool(self.leading and self.leading != self.what),
        }

    def render(self) -> str:
        """§2's layout, for a person or for the model's context."""
        lines = [f"{'FACT' if self.is_fact else 'BELIEF'}", self.what, ""]
        if self.why:
            lines.append("Evidence")
            lines.extend(f"  {'x' if self.disputed else '+'} {w}" for w in self.why)
            lines.append("")
        lines.append("Confidence")
        lines.append(f"  {self.confidence:.3f}")
        lines.append("")
        lines.append("Last verified")
        lines.append(f"  {_ago(self.seconds_since_verified)}")
        lines.append("")
        lines.append("Authority")
        lines.append(f"  {self.authority_label}  ({_AUTHORITY_MEANING[self.authority]})")
        if self.contradictions:
            lines.append("")
            lines.append("Contradictions")
            lines.extend(f"  ! {c}" for c in self.contradictions)
        lines.append("")
        lines.append("Expires")
        lines.append(f"  {_expiry(self.expires_in, self.stale)}")
        return "\n".join(lines)


class EpistemicLedger:
    """The view over beliefs, their evidence and their disagreements."""

    def __init__(self, graph, contradictions=None):
        self.graph = graph
        self.contradictions = contradictions

    def entry(self, belief: Belief, now: float | None = None) -> LedgerEntry:
        now = now if now is not None else time.time()
        disputes = []
        if self.contradictions is not None:
            disputes = [c.summary for c in self.contradictions.for_belief(belief.id)
                        if c.open]
        return LedgerEntry(
            belief_id=belief.id,
            what=belief.claim,
            why=[e.summary for e in belief.evidence],
            source=belief.source,
            confidence=belief.probability,
            age_seconds=now - belief.created_at,
            seconds_since_verified=now - belief.last_verified,
            authority=belief.authority,
            contradictions=disputes,
            disputed=bool(disputes),
            expires_in=(belief.expires_at - now
                        if belief.expires_at is not None else None),
            stale=belief.is_stale(now),
            leading=belief.leading,
        )

    def entries(self, now: float | None = None) -> list[LedgerEntry]:
        """Everything, strongest standing first, then most confident.

        Ordered by AUTHORITY before confidence on purpose: a list sorted by
        number alone puts a confident guess above a measurement, which is the
        exact confusion §2's two examples are drawn to prevent.
        """
        from friday_core.epistemics.beliefs import AUTHORITY_ORDER

        rank = {a: i for i, a in enumerate(AUTHORITY_ORDER)}
        entries = [self.entry(b, now) for b in self.graph.beliefs()]
        entries.sort(key=lambda e: (rank[e.authority], -e.confidence))
        return entries

    def facts(self, now: float | None = None) -> list[LedgerEntry]:
        """Only what was actually observed."""
        return [e for e in self.entries(now) if e.is_fact]

    def render(self, now: float | None = None) -> str:
        entries = self.entries(now)
        if not entries:
            return "Nothing is believed yet."
        return "\n\n---\n\n".join(e.render() for e in entries)

    def as_dict(self, now: float | None = None) -> dict:
        entries = self.entries(now)
        return {
            "entries": [e.as_dict() for e in entries],
            "counts": {
                "total": len(entries),
                "facts": len([e for e in entries if e.is_fact]),
                "disputed": len([e for e in entries if e.disputed]),
                "stale": len([e for e in entries if e.stale]),
            },
        }


def _ago(seconds: float) -> str:
    # Clocks and the `now` a caller passes in do not always agree, and
    # "verified -0 seconds ago" reads as a bug in the ledger rather than a
    # rounding artefact.
    seconds = max(0.0, seconds)
    if seconds < 90:
        return f"{seconds:.0f} seconds ago"
    if seconds < 5400:
        return f"{seconds / 60:.0f} minutes ago"
    return f"{seconds / 3600:.0f} hours ago"


def _expiry(expires_in: float | None, stale: bool) -> str:
    if expires_in is None:
        return "never (check this is deliberate)"
    if stale:
        return f"expired {_ago(-expires_in)}"
    if expires_in < 90:
        return f"{expires_in:.0f} seconds"
    return f"{expires_in / 60:.0f} minutes"
