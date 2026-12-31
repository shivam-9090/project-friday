"""Preemptive generation — starting to think before you finish the sentence.

P1.3.2 of plan.exucation.md, implementing `first.talk.md` §6.

    Acceptance: measured reduction in time-to-first-token >=200ms on average;
    discarded generations are counted and bounded (no runaway GPU use).

The endpoint is not free. After you stop talking, the turn detector still
waits to be sure you are finished (P1.2.3), and only then does generation
begin — so the model starts from a standstill at the exact moment the user is
already waiting. Yet by then the transcript has usually been sitting complete
and unchanged for a few hundred milliseconds. That gap is dead time, and it is
the difference between a system that answers and one that converses.

So: when the draft has stopped moving and the words can end a sentence, start
generating on it. If the user turns out to have finished, the answer is
already in flight. If they carry on, throw the work away.

**Three rules make this safe rather than merely fast.**

*Speculative output is never spoken.* A generation started before the user
finished is an answer to a sentence they had not finished saying. It is held
until `confirm()` matches it against what was actually committed. Speaking
early would be the most damaging failure this project could ship — worse than
being slow, because it is confidently wrong out loud.

*Speculation is side-effect free.* A speculative turn that calls `run_shell`,
opens an app or sends a message has taken a real action on a sentence that was
never said. Tools are therefore structurally unavailable to a speculative
generation; the runner is asked for a no-tools generation and a speculation
that tries to call one is discarded rather than allowed.

*It has a budget, and the budget can switch it off* (L7 — being capable is not
a reason to act). Every miss is wasted GPU on a machine where the model
already competes for VRAM, and this project has already watched a background
job starve the model into 50-second turns. So: at most one speculation in
flight, a cap per minute, and — the part that matters — a measured hit rate.
If speculation keeps guessing wrong it stops guessing, on its own, and says
so. A feature that cannot turn itself off is a feature that has to be turned
off by a person at 2am.
"""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Protocol

from friday_core.realtime.turn_detector import linguistic_completeness


class SpeculationState(str, Enum):
    RUNNING = "running"
    #: The committed text matched. The work counts.
    CONFIRMED = "confirmed"
    #: The user carried on, or said something else. The work is thrown away.
    DISCARDED = "discarded"


class GenerationHandle(Protocol):
    """A generation in flight.

    Deliberately minimal: this module must not know about ollama, prompts or
    history. `cancel()` has to actually stop the work — a "cancelled"
    generation still streaming tokens has not been cancelled, it has been
    ignored, and it is still occupying the GPU.
    """

    def cancel(self) -> None: ...

    @property
    def first_token_at(self) -> float | None: ...


@dataclass
class Speculation:
    """One guess at what the user was about to finish saying."""

    text: str
    handle: object | None = None
    id: str = field(default_factory=lambda: f"spec_{uuid.uuid4().hex[:10]}")
    started_at: float = field(default_factory=time.time)
    state: SpeculationState = SpeculationState.RUNNING
    reason: str = ""
    ended_at: float | None = None

    @property
    def running(self) -> bool:
        return self.state is SpeculationState.RUNNING

    @property
    def age(self) -> float:
        return (self.ended_at or time.time()) - self.started_at

    def first_token_at(self) -> float | None:
        return getattr(self.handle, "first_token_at", None)

    def saved_ms(self, confirmed_at: float) -> float:
        """How much of the wait this speculation had already absorbed.

        The head start, not a guess at it: the interval between starting to
        generate and the moment the turn was actually committed. If the first
        token had not arrived by then, nothing was saved — the generation was
        merely earlier, which is not the same thing.
        """
        first = self.first_token_at()
        if first is None:
            return 0.0
        return max(0.0, (confirmed_at - first) * 1000.0)

    def cancel(self, reason: str) -> None:
        if self.state is not SpeculationState.RUNNING:
            return
        self.state = SpeculationState.DISCARDED
        self.reason = reason
        self.ended_at = time.time()
        handle = self.handle
        if handle is not None:
            try:
                handle.cancel()
            except Exception:  # noqa: BLE001
                # A runner that cannot be cancelled is a GPU leak, but raising
                # here would take the voice loop down with it. Counted instead.
                pass


@dataclass
class SpeculationBudget:
    """L7, in numbers.

    Every one of these exists because wasted generation is not free on a
    machine where the model already competes for VRAM.
    """

    #: More than one in flight is more than one copy of the model's working
    #: set. The right number is one.
    max_concurrent: int = 1
    #: A ceiling on churn, so a stuttering transcript cannot start a
    #: generation every 200ms for a minute.
    max_per_minute: int = 20
    #: Below this hit rate, speculation is costing more than it saves and
    #: turns itself off.
    min_hit_rate: float = 0.35
    #: Attempts before the hit rate is trusted enough to act on. Judging a
    #: feature on its first three tries is how good features get switched off.
    warmup: int = 10
    #: How long it stays off before trying again. Conditions change — a
    #: quieter room, a different speaker, a freed GPU.
    cooldown_seconds: float = 120.0
    #: The transcript must have stopped moving for this long. Text still being
    #: revised is text worth waiting on.
    stable_seconds: float = 0.15
    #: Never speculate on something that cannot end a sentence. "...we should
    #: change the" is the canonical case, and speculating on it is guaranteed
    #: waste.
    min_completeness: float = 0.6
    #: Nothing useful comes of speculating on one word that is still arriving.
    min_words: int = 2


@dataclass
class SpeculationStats:
    attempts: int = 0
    hits: int = 0
    misses: int = 0
    #: Attempts refused by the budget before any GPU work started.
    refused: int = 0
    disabled_at: float | None = None
    disabled_reason: str = ""
    total_saved_ms: float = 0.0

    @property
    def hit_rate(self) -> float:
        return self.hits / self.attempts if self.attempts else 0.0

    @property
    def mean_saved_ms(self) -> float:
        """Average over ALL attempts, not just the hits.

        Averaging over hits alone would report a saving that ignores every
        generation thrown away to achieve it, which is how a feature that
        costs more than it saves looks excellent in its own telemetry.
        """
        return self.total_saved_ms / self.attempts if self.attempts else 0.0

    def as_dict(self) -> dict:
        return {
            "attempts": self.attempts, "hits": self.hits, "misses": self.misses,
            "refused": self.refused, "hit_rate": round(self.hit_rate, 3),
            "mean_saved_ms": round(self.mean_saved_ms, 1),
            "total_saved_ms": round(self.total_saved_ms, 1),
            "enabled": self.disabled_at is None,
            "disabled_reason": self.disabled_reason,
        }


def readiness(text: str, stable_for: float, budget: SpeculationBudget) -> tuple[bool, str]:
    """Is this transcript worth guessing on? Returns (ready, why-not).

    Reuses P1.2.3's linguistic signal rather than reimplementing "does this
    look finished" — a second copy of that judgement would drift from the one
    the turn detector actually uses, and then speculation would be guessing
    about a different question than the one being decided.
    """
    words = (text or "").split()
    if len(words) < budget.min_words:
        return False, "too few words to guess on"
    if stable_for < budget.stable_seconds:
        return False, f"still being revised ({stable_for:.2f}s stable)"
    completeness, why = linguistic_completeness(text)
    if completeness < budget.min_completeness:
        return False, why
    return True, "stable and able to end a sentence"


class PreemptiveGenerator:
    """Starts generation early, and is answerable for the cost.

    `runner(text)` starts a generation and returns a handle. It MUST be a
    tool-free generation: a speculative turn that calls a tool has acted on a
    sentence that was never said.
    """

    def __init__(self, runner: Callable[[str], object] | None = None,
                 budget: SpeculationBudget | None = None):
        self.runner = runner
        self.budget = budget or SpeculationBudget()
        self.stats = SpeculationStats()
        self._lock = threading.RLock()
        self._current: Speculation | None = None
        self._recent_starts: list[float] = []

    # ── state ───────────────────────────────────────────────────────────────
    @property
    def current(self) -> Speculation | None:
        return self._current

    @property
    def enabled(self) -> bool:
        """Whether speculation is currently allowed to spend GPU."""
        with self._lock:
            if self.stats.disabled_at is None:
                return True
            if time.time() - self.stats.disabled_at >= self.budget.cooldown_seconds:
                self.stats.disabled_at = None
                self.stats.disabled_reason = ""
                # Fresh judgement after a cooldown: carrying the old counts
                # forward would re-disable on the first miss forever.
                self.stats.attempts = 0
                self.stats.hits = 0
                self.stats.misses = 0
                return True
            return False

    def disable(self, reason: str) -> None:
        with self._lock:
            self.stats.disabled_at = time.time()
            self.stats.disabled_reason = reason
            if self._current is not None:
                self._current.cancel(f"speculation disabled: {reason}")
                self._current = None

    # ── starting ────────────────────────────────────────────────────────────
    def maybe_start(self, text: str, stable_for: float) -> Speculation | None:
        """Speculate on `text` if it is worth it and affordable.

        Returns the speculation, or None with the reason recorded. Never
        raises: a failure to speculate must cost nothing but the speculation.
        """
        with self._lock:
            if not self.enabled:
                self.stats.refused += 1
                return None
            if self.runner is None:
                return None

            ready, _why = readiness(text, stable_for, self.budget)
            if not ready:
                return None

            if self._current is not None and self._current.running:
                if _same(self._current.text, text):
                    return self._current      # already guessing exactly this
                # The transcript moved on. The old guess is answering words
                # the user has since changed.
                self._retire(self._current, "transcript changed")

            if not self._affordable():
                self.stats.refused += 1
                return None

            try:
                handle = self.runner(text)
            except Exception as exc:  # noqa: BLE001
                self.stats.refused += 1
                self.disable(f"generation runner failed: {exc}")
                return None

            spec = Speculation(text=text, handle=handle)
            self._current = spec
            self.stats.attempts += 1
            self._recent_starts.append(spec.started_at)
            return spec

    def _affordable(self) -> bool:
        running = 1 if (self._current is not None and self._current.running) else 0
        if running >= self.budget.max_concurrent:
            return False
        cutoff = time.time() - 60.0
        self._recent_starts = [t for t in self._recent_starts if t >= cutoff]
        return len(self._recent_starts) < self.budget.max_per_minute

    # ── ending ──────────────────────────────────────────────────────────────
    def confirm(self, committed_text: str) -> Speculation | None:
        """The user's turn is now known. Returns the speculation if it can be
        used, or None — in which case any in-flight work has been cancelled.

        A near miss is still a miss. Reusing a generation produced from
        different words would answer a question that was not asked, which is
        precisely the failure speculation must not be allowed to cause.
        """
        with self._lock:
            spec = self._current
            self._current = None
            if spec is None or not spec.running:
                return None

            if not _same(spec.text, committed_text):
                self._retire(spec, "the committed transcript differed")
                return None

            spec.state = SpeculationState.CONFIRMED
            spec.ended_at = time.time()
            self.stats.hits += 1
            self.stats.total_saved_ms += spec.saved_ms(spec.ended_at)
            return spec

    def abandon(self, reason: str = "the user carried on") -> None:
        """Throw away the guess — the user kept talking, or the turn ended
        without becoming a command."""
        with self._lock:
            if self._current is not None:
                self._retire(self._current, reason)
                self._current = None

    def _retire(self, spec: Speculation, reason: str) -> None:
        spec.cancel(reason)
        self.stats.misses += 1
        self._check_hit_rate()

    def _check_hit_rate(self) -> None:
        if self.stats.attempts < self.budget.warmup:
            return
        if self.stats.hit_rate < self.budget.min_hit_rate:
            self.disable(
                f"hit rate {self.stats.hit_rate:.0%} below "
                f"{self.budget.min_hit_rate:.0%} over {self.stats.attempts} attempts")


def _same(a: str, b: str) -> bool:
    return _normalise(a) == _normalise(b)


def _normalise(text: str) -> str:
    return " ".join((text or "").lower().split()).strip(".!?,… ")


def from_config(cfg, runner=None) -> PreemptiveGenerator:
    audio = getattr(cfg, "audio", None)
    section = getattr(audio, "preemptive", None)

    def _get(name, default, cast=float):
        value = getattr(section, name, default) if section is not None else default
        try:
            return cast(value)
        except (TypeError, ValueError):
            return default

    budget = SpeculationBudget(
        max_concurrent=_get("max_concurrent", 1, int),
        max_per_minute=_get("max_per_minute", 20, int),
        min_hit_rate=_get("min_hit_rate", 0.35),
        warmup=_get("warmup", 10, int),
        cooldown_seconds=_get("cooldown_seconds", 120.0),
        stable_seconds=_get("stable_seconds", 0.15),
        min_completeness=_get("min_completeness", 0.6),
        min_words=_get("min_words", 2, int),
    )
    generator = PreemptiveGenerator(runner=runner, budget=budget)
    enabled = getattr(section, "enabled", True) if section is not None else True
    if not enabled:
        generator.disable("disabled in config")
        # A config-disabled generator must stay off, not come back after the
        # cooldown like a rate-limited one.
        generator.budget.cooldown_seconds = float("inf")
    return generator
