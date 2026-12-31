"""Saying "mhm" back — carefully, and hardly ever.

P1.4.4 of plan.exucation.md, implementing `first.talk.md` §11.

    Acceptance: never fires more than once per N seconds; never enters
    conversation history as a turn.

§11 asks for this and then, in the same breath, warns about it:

    Do not make FRIDAY say "yeah" every six seconds. That would technically
    feel human, specifically the annoying kind.

The plan agrees — "low value, high annoyance risk. Ship behind a config flag,
default off" — and DECISION-7 settles it: **off by default**, shipped so it can
be evaluated with real use rather than argued about.

So this module is written to be *reluctant*. Every rule below removes
opportunities to speak rather than creating them:

    a hard rate limit          at most one per `min_interval` seconds
    a per-utterance limit      at most `max_per_utterance`, however long you
                               talk — a monologue does not earn a grunt every
                               few seconds
    only at a real pause       never over the top of the user's voice
    only once you are going    nothing in the first `min_speech_seconds`
    never when she is speaking full duplex does not mean talking to yourself
    never twice the same       "right. right. right." is worse than silence

**A backchannel is not a turn.** §11 states it three ways — not an interrupt,
not a response, not a memory turn — and the reason it needs stating is that
every existing path here would treat it as one. It must not enter conversation
history, must not become the assistant's "last reply" (the echo filter
compares against that), must not count as her having answered, and must not
reset the wake window. This module therefore returns a *phrase to play*, and
nothing else: it has no access to history, and the caller is tested for not
routing it through the normal speak path.
"""
from __future__ import annotations

import random
import threading
import time
from dataclasses import dataclass, field

#: The tiny safe set from §11. Short, neutral, and free of any content that
#: could be mistaken for an answer — "got it" is deliberately absent, because
#: it asserts understanding she has not demonstrated.
DEFAULT_PHRASES = ("mhm", "right", "okay", "mm")


@dataclass
class BackchannelDecision:
    """Whether to say something, and why not when the answer is no."""

    phrase: str | None
    reason: str

    @property
    def speak(self) -> bool:
        return bool(self.phrase)

    def __str__(self) -> str:  # pragma: no cover - debugging convenience
        return f"{self.phrase!r} ({self.reason})" if self.phrase else f"silent ({self.reason})"


@dataclass
class BackchannelManager:
    """Decides when — almost never — to make a listening noise.

    Off unless `enabled` is set (DECISION-7). Every threshold below is a
    reason NOT to speak; there is no rule here that makes her more talkative.
    """

    enabled: bool = False
    #: Hard floor between backchannels. The acceptance criterion.
    min_interval: float = 8.0
    #: However long the user talks, this is the most they get. A five-minute
    #: monologue does not earn a grunt every eight seconds.
    max_per_utterance: int = 2
    #: Nothing until they have been talking this long — a backchannel in the
    #: first second is not listening, it is interrupting.
    min_speech_seconds: float = 6.0
    #: Only at a genuine pause. Speaking over them is the exact behaviour §9
    #: spends its whole section preventing.
    min_pause_seconds: float = 0.25
    #: A pause longer than this is not a breath, it is the end of the turn —
    #: and the answer belongs there, not a grunt.
    max_pause_seconds: float = 1.0
    phrases: tuple[str, ...] = DEFAULT_PHRASES

    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    _last_at: float = 0.0
    _last_phrase: str = ""
    _this_utterance: int = 0
    _utterance_id: str = ""
    #: Every backchannel actually emitted, for the dashboard. Annoyance is
    #: measurable, and "evaluate with real use" needs a number.
    fired: int = 0
    suppressed: int = 0

    # ── the decision ────────────────────────────────────────────────────────
    def consider(self, *, utterance_id: str = "", speech_seconds: float = 0.0,
                 pause_seconds: float = 0.0, she_is_speaking: bool = False,
                 now: float | None = None) -> BackchannelDecision:
        """Should she make a listening noise right now?

        `utterance_id` scopes `max_per_utterance` — the draft turn's id is the
        natural value, since it is exactly "this thing the user is currently
        saying".
        """
        now = now if now is not None else time.time()
        with self._lock:
            if not self.enabled:
                return self._no("disabled")
            if she_is_speaking:
                # Full duplex does not mean talking to yourself.
                return self._no("she is already speaking")
            if utterance_id and utterance_id != self._utterance_id:
                self._utterance_id = utterance_id
                self._this_utterance = 0
            if speech_seconds < self.min_speech_seconds:
                return self._no(f"only {speech_seconds:.1f}s in")
            if pause_seconds < self.min_pause_seconds:
                return self._no("they are still talking")
            if pause_seconds > self.max_pause_seconds:
                # This is the end of the turn. An answer belongs here.
                return self._no("that is the end of the turn, not a breath")
            if now - self._last_at < self.min_interval:
                return self._no(
                    f"{now - self._last_at:.1f}s since the last one "
                    f"(floor {self.min_interval:.0f}s)")
            if self._this_utterance >= self.max_per_utterance:
                return self._no(
                    f"already said {self._this_utterance} during this utterance")

            phrase = self._pick()
            self._last_at = now
            self._last_phrase = phrase
            self._this_utterance += 1
            self.fired += 1
            return BackchannelDecision(phrase, "listening")

    def _no(self, reason: str) -> BackchannelDecision:
        self.suppressed += 1
        return BackchannelDecision(None, reason)

    def _pick(self) -> str:
        """A different one from last time. "right. right. right." is worse
        than silence."""
        options = [p for p in self.phrases if p != self._last_phrase]
        return random.choice(options or list(self.phrases))

    # ── bookkeeping ─────────────────────────────────────────────────────────
    def reset(self) -> None:
        """New conversation. The rate limit is not a memory worth keeping."""
        with self._lock:
            self._last_at = 0.0
            self._last_phrase = ""
            self._this_utterance = 0
            self._utterance_id = ""

    def stats(self) -> dict:
        return {
            "enabled": self.enabled,
            "fired": self.fired,
            "suppressed": self.suppressed,
            "min_interval": self.min_interval,
        }


def from_config(cfg) -> BackchannelManager:
    audio = getattr(cfg, "audio", None)
    section = getattr(audio, "backchannel", None)
    speak = getattr(section, "speak", None) if section is not None else None

    def _get(name, default, cast=float):
        value = getattr(speak, name, default) if speak is not None else default
        try:
            return cast(value)
        except (TypeError, ValueError):
            return default

    phrases = getattr(speak, "phrases", None) if speak is not None else None
    if not isinstance(phrases, (list, tuple)) or not phrases:
        phrases = DEFAULT_PHRASES

    return BackchannelManager(
        # DECISION-7: off unless someone deliberately turned it on. A truthy
        # default here would ship the annoying kind of human by accident.
        enabled=bool(getattr(speak, "enabled", False)) if speak is not None else False,
        min_interval=_get("min_interval_seconds", 8.0),
        max_per_utterance=_get("max_per_utterance", 2, int),
        min_speech_seconds=_get("min_speech_seconds", 6.0),
        min_pause_seconds=_get("min_pause_seconds", 0.25),
        max_pause_seconds=_get("max_pause_seconds", 1.0),
        phrases=tuple(str(p) for p in phrases),
    )
