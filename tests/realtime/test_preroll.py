"""P1.2.2 — audio pre-roll.

Acceptance criterion from plan.exucation.md:

    an utterance beginning immediately after silence retains its first
    phoneme.

Speech detection is always slightly late. Without a pre-roll, "Actually,
check redis first" reaches STT as "ually, check redis first", which it then
either mangles or drops.

The bug this closes is not the 256ms-vs-400ms tuning. It is that the energy
fallback path — the one that runs when silero fails to load — had NO pre-roll
at all, so on those machines the start of every single utterance was lost
silently.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "backend"))

from friday_core.realtime.preroll import (  # noqa: E402
    DEFAULT_PREROLL_SECONDS, PreRollBuffer, from_config)


def _buffer(seconds=0.4, sr=16000, chunk=512) -> PreRollBuffer:
    return PreRollBuffer(seconds=seconds, sample_rate=sr, chunk_samples=chunk)


# ── the syllable that would otherwise be lost ───────────────────────────────

def test_audio_from_before_detection_is_kept():
    b = _buffer()
    for i in range(5):
        b.add(f"chunk{i}")

    assert b.drain() == ["chunk0", "chunk1", "chunk2", "chunk3", "chunk4"]


def test_the_oldest_audio_falls_off_once_full():
    b = _buffer(seconds=0.1, chunk=512)   # 0.1 / 0.032 -> ceil -> 4 chunks
    for i in range(10):
        b.add(i)

    held = b.drain()
    assert held == [6, 7, 8, 9]
    assert len(held) == b.capacity == 4


def test_draining_empties_the_buffer():
    """Otherwise the same chunks are prepended to the NEXT utterance too, and
    the same words appear twice in a transcript."""
    b = _buffer()
    b.add("a")

    assert b.drain() == ["a"]
    assert b.drain() == []


def test_peeking_does_not_empty_it():
    b = _buffer()
    b.add("a")

    assert b.peek() == ["a"]
    assert len(b) == 1


# ── sizing is honest ────────────────────────────────────────────────────────

def test_capacity_rounds_up_not_down():
    """Rounding down would quietly retain LESS than asked for, which is the
    exact failure this buffer exists to prevent."""
    b = PreRollBuffer(seconds=0.4, sample_rate=16000, chunk_samples=512)

    assert b.capacity * 512 / 16000 >= 0.4


def test_the_configured_duration_is_actually_held():
    b = _buffer(seconds=0.4)
    for i in range(100):
        b.add(i)

    assert b.held_seconds >= 0.4
    assert b.is_full


def test_capacity_follows_the_chunk_size():
    """The old inline version was a bare maxlen=8, which meant "256ms" for one
    particular chunk size only — change the block size and the retained
    duration silently changed with it."""
    small = PreRollBuffer(seconds=0.4, sample_rate=16000, chunk_samples=256)
    large = PreRollBuffer(seconds=0.4, sample_rate=16000, chunk_samples=1024)

    assert small.capacity > large.capacity
    assert small.capacity * 256 / 16000 == pytest.approx(0.4, abs=0.02)
    assert large.capacity * 1024 / 16000 == pytest.approx(0.4, abs=0.07)


def test_the_shipped_default_is_inside_the_recommended_band():
    """first.talk.md §5 gives 300-500ms."""
    assert 0.3 <= DEFAULT_PREROLL_SECONDS <= 0.5


def test_zero_disables_it_cleanly():
    b = _buffer(seconds=0.0)
    b.add("a")

    assert b.drain() == []
    assert b.capacity == 0


def test_nonsense_dimensions_are_rejected_loudly():
    with pytest.raises(ValueError):
        PreRollBuffer(sample_rate=0)
    with pytest.raises(ValueError):
        PreRollBuffer(chunk_samples=0)


# ── config ──────────────────────────────────────────────────────────────────

def test_config_drives_the_duration():
    cfg = MagicMock()
    cfg.audio.preroll_seconds = 0.5

    assert from_config(cfg, 16000, 512).seconds == 0.5


def test_a_bad_config_value_falls_back_rather_than_crashing():
    cfg = MagicMock()
    cfg.audio.preroll_seconds = "not a number"

    assert from_config(cfg, 16000, 512).seconds == DEFAULT_PREROLL_SECONDS


def test_the_shipped_config_sets_it():
    from friday import config

    cfg = config.load(str(ROOT / "backend" / "config.yaml"))

    assert 0.3 <= float(cfg.audio.preroll_seconds) <= 0.5


# ── both recording paths use it ─────────────────────────────────────────────

def test_the_energy_fallback_path_now_has_a_preroll():
    """THE gap. This path runs when silero fails to load, and it kept nothing
    at all — the start of every utterance was lost on those machines."""
    source = (ROOT / "backend" / "friday" / "audio.py").read_text()
    start = source.index("def _record_energy")
    body = source[start:source.index("def _playback_deadline")]

    assert "preroll_from_config" in body
    assert "preroll.drain()" in body
    assert "preroll.add(frame)" in body


def test_the_silero_path_uses_the_same_implementation():
    source = (ROOT / "backend" / "friday" / "audio.py").read_text()
    start = source.index("def _record_silero")
    body = source[start:source.index("def _rms")]

    assert "preroll_from_config" in body
    assert "deque(maxlen=8)" not in body, "the hardcoded 256ms buffer is back"


def test_neither_path_hardcodes_a_chunk_count():
    source = (ROOT / "backend" / "friday" / "audio.py").read_text()

    assert "maxlen=8" not in source


def test_the_microphone_keeps_the_config_the_preroll_needs():
    from friday.audio import Microphone

    cfg = MagicMock()
    cfg.audio.sample_rate = 16000
    cfg.audio.silence_rms = 0.01
    cfg.audio.silence_seconds = 0.45
    cfg.audio.max_seconds = 30
    cfg.audio.min_seconds = 0.5
    cfg.audio.vad = "energy"

    assert Microphone(cfg).cfg is cfg
