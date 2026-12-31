"""What FRIDAY is actually good at, measured rather than asserted.

P3.2.3 of plan.exucation.md, implementing `4th-talk.md` §4 and `5th.talk.md`
§9.

    Acceptance: reliability numbers derive from Phase 0 span history, not from
    hand-written constants.

The acceptance criterion is the design. Every reliability number in this
system so far has been asserted by a person: the source reliabilities in the
belief bridge, the risk levels in the kernel, the "0.9" defaults scattered
through the epistemic layer. Asserted numbers are fine as a starting point and
dangerous as a permanent state, because nothing ever contradicts them — a tool
that fails half the time keeps its hand-written 0.95 forever, and every belief
drawn from it inherits a confidence it has not earned.

The spans have been recording every tool call and every stage since Phase 0.
That history is the measurement, and it is already there.

**A reliability from two samples is not a reliability.** This is the same rule
prosody applies to an unvoiced frame and interoception applies to a failed
probe: below a minimum sample size the honest answer is UNKNOWN, and a
confident 100% from two successes is worse than no number at all, because
something downstream will weigh it.

**Recency matters more than the total.** A tool that failed constantly last
month and has worked all week is working. An average over all time hides
exactly the change worth knowing about, so the window is bounded and the
sample count travels with the number.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

#: Below this many observations, there is no reliability to report. Ten is
#: enough for a rate to mean something and small enough to be reachable in a
#: day of real use.
MIN_SAMPLES = 10

#: How far back to look. A tool that failed constantly last month and has
#: worked all week is working, and an all-time average hides exactly that.
DEFAULT_WINDOW = 7 * 24 * 3600.0


@dataclass
class CapabilityProfile:
    """Measured behaviour of one capability."""

    name: str
    attempts: int = 0
    failures: int = 0
    #: None when there is not enough evidence. NOT 1.0, and not 0.0.
    reliability: float | None = None
    median_ms: float | None = None
    p95_ms: float | None = None
    last_used: float | None = None

    @property
    def known(self) -> bool:
        return self.reliability is not None

    @property
    def confidence(self) -> float:
        """How much to trust the reliability figure itself.

        Rises with sample count and saturates: a rate from 200 observations is
        not twenty times better founded than one from ten, and pretending
        otherwise would make old capabilities unchallengeable.
        """
        if self.attempts <= 0:
            return 0.0
        return min(1.0, self.attempts / 100.0)

    def describe(self) -> str:
        if not self.known:
            return (f"{self.name}: not enough evidence "
                    f"({self.attempts} observation(s))")
        latency = f", median {self.median_ms:.0f}ms" if self.median_ms else ""
        return (f"{self.name}: {self.reliability:.0%} over {self.attempts} "
                f"call(s){latency}")

    def as_dict(self) -> dict:
        return {"name": self.name, "attempts": self.attempts,
                "failures": self.failures, "reliability": self.reliability,
                "confidence": round(self.confidence, 3),
                "median_ms": self.median_ms, "p95_ms": self.p95_ms,
                "last_used": self.last_used, "known": self.known}


class SelfModel:
    """What she can do, and how well, from the black box."""

    def __init__(self, *, window: float = DEFAULT_WINDOW,
                 min_samples: int = MIN_SAMPLES):
        self.window = window
        self.min_samples = min_samples

    # ── measuring ───────────────────────────────────────────────────────────
    def profiles(self, spans=None, *, now: float | None = None
                 ) -> dict[str, CapabilityProfile]:
        """Measure every capability the spans have seen."""
        spans = self._spans(spans)
        now = now if now is not None else time.time()
        cutoff = now - self.window

        grouped: dict[str, list] = {}
        for span in spans:
            name = getattr(span, "name", "")
            if not name.startswith(("tool.", "stt.", "llm.", "tts.")):
                continue
            ended = getattr(span, "ended_at", None)
            if ended is not None and ended < cutoff:
                continue
            grouped.setdefault(name, []).append(span)

        return {name: self._profile(name, group)
                for name, group in grouped.items()}

    def profile(self, name: str, spans=None) -> CapabilityProfile:
        return self.profiles(spans).get(name, CapabilityProfile(name=name))

    def _profile(self, name: str, spans: list) -> CapabilityProfile:
        attempts = len(spans)
        failures = len([s for s in spans if getattr(s, "failed", False)])
        durations = sorted(s.duration_ms for s in spans
                           if getattr(s, "duration_ms", None) is not None)

        profile = CapabilityProfile(
            name=name, attempts=attempts, failures=failures,
            last_used=max((getattr(s, "ended_at", None) or 0) for s in spans) or None,
        )
        if durations:
            profile.median_ms = round(durations[len(durations) // 2], 1)
            profile.p95_ms = round(durations[min(len(durations) - 1,
                                                 int(len(durations) * 0.95))], 1)
        if attempts >= self.min_samples:
            profile.reliability = round((attempts - failures) / attempts, 3)
        return profile

    def reliability_of(self, name: str, spans=None) -> float | None:
        """The measured reliability, or None.

        None means "not measured", and callers must treat it as a reason to
        use their own default rather than as a low score. Returning 0.0 for an
        unmeasured capability would make everything new look broken.
        """
        return self.profile(name, spans).reliability

    # ── reading ─────────────────────────────────────────────────────────────
    def weakest(self, spans=None, *, limit: int = 5) -> list[CapabilityProfile]:
        """The measured capabilities that fail most. Unmeasured ones are
        excluded — "we do not know" is not evidence of being bad."""
        measured = [p for p in self.profiles(spans).values() if p.known]
        return sorted(measured, key=lambda p: p.reliability)[:limit]

    def slowest(self, spans=None, *, limit: int = 5) -> list[CapabilityProfile]:
        measured = [p for p in self.profiles(spans).values()
                    if p.p95_ms is not None]
        return sorted(measured, key=lambda p: -p.p95_ms)[:limit]

    def as_dict(self, spans=None) -> dict:
        profiles = self.profiles(spans)
        measured = [p for p in profiles.values() if p.known]
        return {
            "capabilities": [p.as_dict() for p in profiles.values()],
            "measured": len(measured),
            "unmeasured": len(profiles) - len(measured),
            "weakest": [p.name for p in self.weakest(spans)],
        }

    @staticmethod
    def _spans(spans):
        if spans is not None:
            return spans
        try:
            from friday_core.observability.spans import collector

            return collector().spans()
        except Exception:  # noqa: BLE001
            return []


_MODEL: SelfModel | None = None


def self_model() -> SelfModel:
    global _MODEL
    if _MODEL is None:
        _MODEL = SelfModel()
    return _MODEL
