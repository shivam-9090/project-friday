"""An internal clock — duration, not the time of day.

P3.3.1 of plan.exucation.md, implementing `4th-talk.md` §12.

    Not merely current time. A persistent perception of duration.

    How long have I been waiting? How long has this process been unhealthy?
    How long since this promise was made? How unusual is this duration?

    Docker build normally 4-6 minutes. Current build: 19 minutes. Something
    abnormal. **No LLM required.**

    Acceptance: a Docker build running 19 minutes against a 4-6 minute
    baseline is flagged as abnormal with no LLM call.

"No LLM required" is not an optimisation note, it is the design. Asking a
model whether nineteen minutes is a long time for a docker build gets an
answer that sounds right and is not grounded in anything — the model has never
seen this machine's builds. The baseline is in the history, the comparison is
arithmetic, and paying a model call for it buys a chance to be wrong.

**A baseline needs enough history to be a baseline.** Two builds do not
establish that four minutes is normal, and flagging the third as abnormal
because it took six is how a system trains people to ignore it. Below a
minimum sample count the honest answer is "no baseline yet" — the same rule
the self model applies to reliability and prosody to an unvoiced frame.

**Abnormal is not the same as bad.** A build finishing in forty seconds
against a five-minute baseline is equally unusual and probably means it did
nothing. Both directions are reported, because a cache that silently stopped
working looks exactly like a fast build.
"""
from __future__ import annotations

import statistics
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum

#: Below this many completed runs there is no baseline. Five is enough for a
#: median to mean something and small enough to be reached in a day.
MIN_HISTORY = 5

#: How many median-absolute-deviations away is "unusual". MAD rather than
#: standard deviation because one 40-minute build should not widen the band
#: enough to hide the next one — which is exactly what a mean and a standard
#: deviation do.
UNUSUAL_MADS = 3.0

#: Runs older than this stop informing the baseline. What "normal" means for a
#: docker build changes when the Dockerfile does.
DEFAULT_WINDOW = 30 * 24 * 3600.0


class Unusual(str, Enum):
    NORMAL = "normal"
    #: Taking much longer than usual.
    SLOW = "slow"
    #: Finishing much faster than usual — which is not good news by default. A
    #: cache that silently stopped working looks exactly like a fast build.
    FAST = "fast"
    #: Not enough history to say.
    NO_BASELINE = "no_baseline"


@dataclass
class Baseline:
    """What normal looks like for one kind of thing."""

    kind: str
    samples: int = 0
    median: float | None = None
    #: Median absolute deviation. The spread that one outlier cannot widen.
    mad: float | None = None
    low: float | None = None
    high: float | None = None

    @property
    def known(self) -> bool:
        return self.median is not None

    def describe(self) -> str:
        if not self.known:
            return f"{self.kind}: no baseline yet ({self.samples} run(s))"
        return (f"{self.kind}: normally {_duration(self.low)}"
                f"-{_duration(self.high)} (median {_duration(self.median)}, "
                f"{self.samples} runs)")


@dataclass
class Duration:
    """How long something took, and how unusual that is."""

    kind: str
    seconds: float
    verdict: Unusual = Unusual.NO_BASELINE
    baseline: Baseline | None = None

    @property
    def abnormal(self) -> bool:
        return self.verdict in (Unusual.SLOW, Unusual.FAST)

    def describe(self) -> str:
        if self.verdict is Unusual.NO_BASELINE:
            return (f"{self.kind} took {_duration(self.seconds)}; no baseline "
                    f"to compare against yet")
        if not self.abnormal:
            return f"{self.kind} took {_duration(self.seconds)}, which is normal"
        normally = (f"normally {_duration(self.baseline.low)}-"
                    f"{_duration(self.baseline.high)}") if self.baseline else ""
        word = "much longer than usual" if self.verdict is Unusual.SLOW \
            else "much faster than usual"
        return f"{self.kind} took {_duration(self.seconds)} — {word} ({normally})"

    def as_dict(self) -> dict:
        return {"kind": self.kind, "seconds": round(self.seconds, 2),
                "verdict": self.verdict.value, "abnormal": self.abnormal,
                "summary": self.describe()}


@dataclass
class Ongoing:
    """Something still running. The interesting case — §12's example is about
    a build that has not finished, and waiting for it to end before noticing
    it is abnormal defeats the purpose."""

    kind: str
    started_at: float = field(default_factory=time.time)
    label: str = ""
    id: str = field(default_factory=lambda: f"dur_{uuid.uuid4().hex[:8]}")

    def elapsed(self, now: float | None = None) -> float:
        return (now if now is not None else time.time()) - self.started_at


class Clock:
    """Duration perception: what is normal, what is not, and what is overdue."""

    def __init__(self, *, window: float = DEFAULT_WINDOW,
                 min_history: int = MIN_HISTORY, unusual: float = UNUSUAL_MADS):
        self.window = window
        self.min_history = min_history
        self.unusual = unusual
        self._lock = threading.RLock()
        #: kind -> [(finished_at, seconds)]
        self._history: dict[str, list[tuple[float, float]]] = {}
        self._ongoing: dict[str, Ongoing] = {}

    # ── watching something happen ───────────────────────────────────────────
    def start(self, kind: str, label: str = "") -> Ongoing:
        ongoing = Ongoing(kind=kind, label=label)
        with self._lock:
            self._ongoing[ongoing.id] = ongoing
        return ongoing

    def finish(self, ongoing_id: str, *, now: float | None = None) -> Duration | None:
        with self._lock:
            ongoing = self._ongoing.pop(ongoing_id, None)
        if ongoing is None:
            return None
        return self.record(ongoing.kind, ongoing.elapsed(now), now=now)

    def record(self, kind: str, seconds: float, *,
               now: float | None = None) -> Duration:
        """Note that something took this long, and say how unusual it was.

        The verdict is computed against the baseline BEFORE this run is added,
        or a sufficiently abnormal run would partly normalise itself.
        """
        verdict = self.judge(kind, seconds, now=now)
        with self._lock:
            self._history.setdefault(kind, []).append(
                ((now if now is not None else time.time()), float(seconds)))
        return verdict

    def judge(self, kind: str, seconds: float, *,
              now: float | None = None) -> Duration:
        """How unusual is this duration? Arithmetic, no model."""
        baseline = self.baseline(kind, now=now)
        if not baseline.known:
            return Duration(kind=kind, seconds=seconds,
                            verdict=Unusual.NO_BASELINE, baseline=baseline)
        if seconds > baseline.high:
            verdict = Unusual.SLOW
        elif seconds < baseline.low:
            verdict = Unusual.FAST
        else:
            verdict = Unusual.NORMAL
        return Duration(kind=kind, seconds=seconds, verdict=verdict,
                        baseline=baseline)

    # ── things still running ────────────────────────────────────────────────
    def running(self) -> list[Ongoing]:
        return list(self._ongoing.values())

    def overrunning(self, now: float | None = None) -> list[Duration]:
        """Things that are ALREADY abnormal without having finished.

        §12's example is a build that has not ended. Waiting for it to finish
        before noticing it is abnormal is noticing far too late — the whole
        value is knowing at minute nineteen rather than at minute forty.
        """
        now = now if now is not None else time.time()
        out = []
        for ongoing in self.running():
            verdict = self.judge(ongoing.kind, ongoing.elapsed(now), now=now)
            if verdict.verdict is Unusual.SLOW:
                out.append(verdict)
        return out

    # ── baselines ───────────────────────────────────────────────────────────
    def baseline(self, kind: str, *, now: float | None = None) -> Baseline:
        now = now if now is not None else time.time()
        cutoff = now - self.window
        with self._lock:
            samples = [s for at, s in self._history.get(kind, []) if at >= cutoff]

        baseline = Baseline(kind=kind, samples=len(samples))
        if len(samples) < self.min_history:
            return baseline

        median = statistics.median(samples)
        deviations = [abs(s - median) for s in samples]
        mad = statistics.median(deviations)
        # A perfectly consistent thing has a MAD of zero, and a band of zero
        # width would flag every run that differs by a millisecond. Fall back
        # to a proportion of the median.
        spread = mad if mad > 0 else median * 0.25
        baseline.median = median
        baseline.mad = mad
        baseline.low = max(0.0, median - self.unusual * spread)
        baseline.high = median + self.unusual * spread
        return baseline

    def baselines(self) -> dict[str, Baseline]:
        return {kind: self.baseline(kind) for kind in self._history}

    # ── promises ────────────────────────────────────────────────────────────
    @staticmethod
    def elapsed_since(when: float, now: float | None = None) -> float:
        return (now if now is not None else time.time()) - when

    def overdue(self, when: float, allowed: float,
                now: float | None = None) -> bool:
        """§12's other example: "give me 10 minutes", twelve minutes later."""
        return self.elapsed_since(when, now) > allowed

    def as_dict(self) -> dict:
        return {
            "baselines": {k: b.describe() for k, b in self.baselines().items()},
            "running": [{"kind": o.kind, "label": o.label,
                         "elapsed": round(o.elapsed(), 1)}
                        for o in self.running()],
            "overrunning": [d.as_dict() for d in self.overrunning()],
        }


def _duration(seconds: float | None) -> str:
    if seconds is None:
        return "?"
    if seconds < 90:
        return f"{seconds:.0f}s"
    if seconds < 5400:
        return f"{seconds / 60:.0f}m"
    return f"{seconds / 3600:.1f}h"


_CLOCK: Clock | None = None
_LOCK = threading.Lock()


def clock() -> Clock:
    global _CLOCK
    with _LOCK:
        if _CLOCK is None:
            _CLOCK = Clock()
        return _CLOCK


def reset() -> None:
    global _CLOCK
    with _LOCK:
        _CLOCK = None
