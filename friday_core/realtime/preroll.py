"""Audio pre-roll — keeping the syllable that arrives before anyone notices.

P1.2.2 of plan.exucation.md, implementing `first.talk.md` §5.

Speech detection is always slightly late. By the time a VAD is confident you
started talking, you already said something — and if the recording begins at
the moment of detection, that something is gone:

    you say      "Actually, check redis first"
    she receives     "ually, check redis first"

which STT then either mangles or drops. So a small circular buffer holds the
most recent audio at all times, and when speech IS detected the buffer is
prepended to the recording. OpenAI's realtime VAD exposes the same idea as
configurable prefix padding.

**Why this is its own module rather than four lines inline.** It already
existed inline in the silero path at ~256ms — below the 300-500ms the design
calls for — and did not exist AT ALL in the energy fallback path, which is
the one that runs when silero fails to load. A machine that fell back to
energy VAD lost the start of every single utterance, silently. One
implementation, used by both, is how that stops being possible.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Iterable, Sequence

#: `first.talk.md` §5 gives 300-500ms. 400ms sits in the middle: long enough
#: to cover a late detection, short enough that the buffer cannot accumulate
#: meaningful room noise ahead of the speech it is protecting.
DEFAULT_PREROLL_SECONDS = 0.4


class PreRollBuffer:
    """The most recent `seconds` of audio, always available.

    Sized in CHUNKS, computed from the chunk duration, so a caller changing
    its block size does not silently change how much audio is retained — the
    old inline version was a bare `maxlen=8`, which meant "256ms" only for one
    particular chunk size and nobody would have noticed if that changed.
    """

    def __init__(self, seconds: float = DEFAULT_PREROLL_SECONDS,
                 sample_rate: int = 16000, chunk_samples: int = 512):
        if sample_rate <= 0 or chunk_samples <= 0:
            raise ValueError("sample_rate and chunk_samples must be positive")
        self.seconds = max(0.0, float(seconds))
        self.sample_rate = int(sample_rate)
        self.chunk_samples = int(chunk_samples)

        chunk_seconds = self.chunk_samples / self.sample_rate
        # ceil, not floor: rounding DOWN would quietly retain less than asked
        # for, which is the failure this buffer exists to prevent.
        self.capacity = max(0, math.ceil(self.seconds / chunk_seconds)) if self.seconds else 0
        self._chunks: deque = deque(maxlen=self.capacity) if self.capacity else deque(maxlen=0)

    # ── filling ─────────────────────────────────────────────────────────────
    def add(self, chunk) -> None:
        """Record one chunk. Call this for every chunk while NOT collecting."""
        if self.capacity:
            self._chunks.append(chunk)

    def extend(self, chunks: Iterable) -> None:
        for chunk in chunks:
            self.add(chunk)

    # ── using ───────────────────────────────────────────────────────────────
    def drain(self) -> list:
        """Everything held, oldest first, and empty the buffer.

        Draining is deliberate: once these chunks are part of a recording they
        must not also be prepended to the NEXT one, which would duplicate audio
        and make the same words appear twice in a transcript.
        """
        held = list(self._chunks)
        self._chunks.clear()
        return held

    def peek(self) -> list:
        return list(self._chunks)

    def clear(self) -> None:
        self._chunks.clear()

    # ── introspection ───────────────────────────────────────────────────────
    def __len__(self) -> int:
        return len(self._chunks)

    @property
    def held_seconds(self) -> float:
        return len(self._chunks) * self.chunk_samples / self.sample_rate

    @property
    def is_full(self) -> bool:
        return self.capacity > 0 and len(self._chunks) == self.capacity

    def __repr__(self) -> str:  # pragma: no cover - debugging convenience
        return (f"PreRollBuffer({self.held_seconds:.2f}s held / "
                f"{self.seconds:.2f}s, {len(self._chunks)}/{self.capacity} chunks)")


def from_config(cfg, sample_rate: int, chunk_samples: int) -> PreRollBuffer:
    """Build from `audio.preroll_seconds`, falling back to the default."""
    audio = getattr(cfg, "audio", None)
    seconds = getattr(audio, "preroll_seconds", DEFAULT_PREROLL_SECONDS)
    try:
        seconds = float(seconds)
    except (TypeError, ValueError):
        seconds = DEFAULT_PREROLL_SECONDS
    return PreRollBuffer(seconds=seconds, sample_rate=sample_rate,
                         chunk_samples=chunk_samples)
