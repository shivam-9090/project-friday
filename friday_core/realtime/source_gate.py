"""Source gating — is that FRIDAY's voice, or yours?

P1.2.4 of plan.exucation.md, implementing `first.talk.md` §12.

    The microphone hears FRIDAY saying "Docker is healthy." STT hears it too.
    FRIDAY concludes that someone requested Docker. A magnificent
    self-sustaining conversation with itself follows.

That is not hypothetical here. It has happened repeatedly: her own reply
coming back as `[heard] opening youtube for you`, a barge-in monitor
triggering on room noise so every reply cut itself off, and a cascade of
fallbacks answering fallbacks.

**The hard part is that muting is not an option.** Full duplex means listening
WHILE speaking — that is the entire point of the phase. A gate that goes deaf
during playback would prevent self-echo perfectly and destroy barge-in with
it. So audio captured during playback is suspect, not discarded, and the gate
weighs evidence about whose voice it is:

    against you   captured while she was speaking, at echo-level energy
    against you   the words match what she is saying right now
    against you   arrived inside the echo tail after she stopped
    FOR you       energy clearly above her own echo baseline
    FOR you       words that are nothing like hers

**The bar is zero, not "rare".** A single self-transcription can start a loop
that talks over the user indefinitely, so where evidence is genuinely
ambiguous this rejects. The cost of that asymmetry is a rare lost interjection
during playback, which the user can simply repeat; the cost of the opposite is
an assistant arguing with itself.

Text overlap is the LAST line of defence here, not the first. The existing
`_should_ignore` leads with it, which is why it needed a 5-second window and
still let echoes through — by the time you are comparing transcripts you have
already paid for a transcription of your own voice and are guessing.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from enum import Enum

_WORD = re.compile(r"[a-z0-9']+")


class Source(str, Enum):
    USER = "user"
    SELF = "self"
    #: Genuinely unclear. Treated as SELF, because the failure modes are not
    #: symmetric — see the module docstring.
    UNCERTAIN = "uncertain"


@dataclass
class GateDecision:
    source: Source
    reason: str
    confidence: float = 1.0

    @property
    def accept(self) -> bool:
        return self.source is Source.USER

    def __str__(self) -> str:  # pragma: no cover - debugging convenience
        return f"{self.source.value.upper()} ({self.reason})"


@dataclass
class PlaybackWindow:
    """One stretch of FRIDAY speaking."""

    text: str
    started_at: float
    ended_at: float | None = None

    def contains(self, when: float) -> bool:
        if when < self.started_at:
            return False
        return self.ended_at is None or when <= self.ended_at


@dataclass
class SourceGate:
    """Decides whether captured audio is the user or FRIDAY hearing herself."""

    #: How long after playback stops the room is still ringing with it. Wider
    #: than it sounds: speaker decay, reverb and the STT window all overlap.
    echo_tail_seconds: float = 0.8
    #: How much louder than her own echo the user must be to count as a proven
    #: interruption while she is mid-sentence.
    barge_energy_ratio: float = 2.3
    #: Word overlap with her own speech that reads as an echo.
    echo_overlap: float = 0.5
    #: Windows are kept this long for the text comparison and then dropped.
    memory_seconds: float = 15.0

    _windows: list[PlaybackWindow] = field(default_factory=list, repr=False)

    # ── recording what she said ─────────────────────────────────────────────
    def playback_started(self, text: str, at: float | None = None) -> PlaybackWindow:
        window = PlaybackWindow(text=text or "", started_at=at or time.time())
        self._windows.append(window)
        self._prune()
        return window

    def playback_stopped(self, at: float | None = None) -> None:
        """Close EVERY open window, not just the most recent one.

        This closed one and returned, and `_stream_speak` opens many per turn
        — one before synthesis begins and one for each phrase as it is
        produced — while calling this exactly once in its `finally`. So every
        turn left N-1 windows open forever, `is_speaking` answered True from
        then on, and the gate rejected every utterance with "captured while
        she was speaking".

        Live, that was total deafness after the first reply: "can you open
        youtube?", "hey friday", and "why didn't you answer me?" all dropped,
        which is precisely the failure the gate was built to prevent, caused
        by the gate.
        """
        when = at or time.time()
        for window in self._windows:
            if window.ended_at is None:
                window.ended_at = when

    def _prune(self) -> None:
        cutoff = time.time() - self.memory_seconds
        self._windows = [w for w in self._windows
                         if (w.ended_at or w.started_at) >= cutoff]

    #: A window left open longer than this is a bookkeeping failure, not
    #: speech. Nothing she says takes a minute, and the cost of being wrong in
    #: this direction is going deaf — so an unclosed window stops counting
    #: rather than silencing her forever.
    max_window_seconds: float = 60.0

    def is_speaking(self, when: float | None = None) -> bool:
        when = when if when is not None else time.time()
        return any(w.contains(when)
                   and when - w.started_at <= self.max_window_seconds
                   for w in self._windows)

    def seconds_since_playback(self, when: float | None = None) -> float | None:
        when = when if when is not None else time.time()
        ended = [w.ended_at for w in self._windows
                 if w.ended_at is not None and w.ended_at <= when]
        return (when - max(ended)) if ended else None

    def spoken_text_around(self, when: float, slack: float = 2.0) -> str:
        """Everything she was saying near `when` — the text to compare against."""
        parts = [w.text for w in self._windows
                 if w.started_at - slack <= when <= (w.ended_at or when) + slack]
        return " ".join(p for p in parts if p)

    # ── the decision ────────────────────────────────────────────────────────
    def classify(self, *, transcript: str = "", captured_at: float | None = None,
                 energy_ratio: float | None = None,
                 proven_barge_in: bool = False) -> GateDecision:
        """Whose voice was that?

        `energy_ratio` is captured RMS over her own echo baseline, which the
        barge monitor already tracks. `proven_barge_in` means a monitor has
        already established the user's voice rose above her own — the only
        signal strong enough to bypass the gate entirely.
        """
        when = captured_at if captured_at is not None else time.time()

        # A proven barge-in is exactly what the gate exists to let through.
        # Re-judging it here is how a real interruption gets eaten.
        if proven_barge_in:
            return GateDecision(Source.USER, "proven barge-in", 1.0)

        speaking = self.is_speaking(when)
        since = self.seconds_since_playback(when)
        her_text = self.spoken_text_around(when)

        # ── while she is speaking ───────────────────────────────────────────
        if speaking:
            if energy_ratio is not None and energy_ratio >= self.barge_energy_ratio:
                return GateDecision(
                    Source.USER,
                    f"energy {energy_ratio:.1f}x her echo baseline", 0.9)

            overlap = _overlap(transcript, her_text)
            if overlap >= self.echo_overlap:
                return GateDecision(
                    Source.SELF,
                    f"{overlap:.0%} of the words match what she is saying", 0.95)

            if energy_ratio is None:
                # No energy evidence and no text match. This is the ambiguous
                # case, and it resolves against acceptance: one self-echo can
                # start a loop that talks over the user indefinitely, whereas
                # a lost interjection can be repeated.
                return GateDecision(
                    Source.UNCERTAIN,
                    "captured while she was speaking, with no evidence "
                    "either way", 0.5)

            return GateDecision(
                Source.SELF,
                f"energy {energy_ratio:.1f}x is within her own echo", 0.8)

        # ── just after she stopped ──────────────────────────────────────────
        if since is not None and since <= self.echo_tail_seconds:
            overlap = _overlap(transcript, her_text)
            if overlap >= self.echo_overlap:
                return GateDecision(
                    Source.SELF,
                    f"echo tail {since:.2f}s after she stopped, "
                    f"{overlap:.0%} word match", 0.95)
            if not transcript.strip():
                return GateDecision(
                    Source.SELF,
                    f"echo tail {since:.2f}s after she stopped, nothing said",
                    0.7)
            return GateDecision(
                Source.USER,
                f"{since:.2f}s after she stopped, and the words are different",
                0.75)

        # ── she is not speaking and has not just stopped ────────────────────
        return GateDecision(Source.USER, "she was not speaking", 1.0)


def _overlap(transcript: str, spoken: str) -> float:
    """Fraction of the transcript's words that appear in her own speech.

    Directional on purpose: "did SHE say this?" not "are these similar?". A
    short echo fragment of a long reply should score high, which a symmetric
    measure like Jaccard would not.
    """
    heard = set(_WORD.findall((transcript or "").lower()))
    hers = set(_WORD.findall((spoken or "").lower()))
    if not heard or not hers:
        return 0.0
    return len(heard & hers) / len(heard)


def from_config(cfg) -> SourceGate:
    audio = getattr(cfg, "audio", None)
    gate = getattr(audio, "source_gate", None)

    def _get(name, default):
        value = getattr(gate, name, default) if gate is not None else default
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    return SourceGate(
        echo_tail_seconds=_get("echo_tail_seconds", 0.8),
        barge_energy_ratio=_get("barge_energy_ratio", 2.3),
        echo_overlap=_get("echo_overlap", 0.5),
    )
