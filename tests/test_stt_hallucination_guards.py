"""faster-whisper is the ACTIVE STT engine (config stt.engine), but it was
the only engine in stt.py missing every anti-hallucination guard that the
openai-whisper engine has always passed. Live consequence, 2026-08-07 — both
of these were logged as `[heard]` user commands from near-silent audio:

    [heard] shivam, boss.  start song.  shivam, boss.  shivam, boss.
            shivam, boss.  shivam, boss.
    [heard] leh, 2 lakhs are deducted.  i have become a man of the hour.
            how many man of the hour?  i have become a man of the hour.

The first is a textbook `condition_on_previous_text` repetition loop, and it
was seeded by our own `initial_prompt` — which literally contains
"shivam, boss." as wake/name vocabulary bias. The bias prompt was being
handed back to us as if the user had spoken it.

These tests pin the decode parameters rather than the transcript, since the
failure is entirely in how the decoder is configured.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))


def _transcribe_kwargs():
    """Run FasterWhisperSTT.transcribe against a mocked model and return the
    kwargs it passed to faster-whisper."""
    from friday.stt import FasterWhisperSTT

    stt = object.__new__(FasterWhisperSTT)
    stt.language = "en"
    stt.beam_size = 5
    stt.prompt = "baymax. shivam, boss."
    stt.model = MagicMock()
    stt.model.transcribe.return_value = ([], None)

    stt.transcribe(np.zeros(16000, dtype=np.float32))

    return stt.model.transcribe.call_args.kwargs


def test_previous_text_conditioning_is_off():
    """Defaults to True in faster-whisper; that default is what turned one
    spurious "shivam, boss." into an endless repetition of it."""
    assert _transcribe_kwargs()["condition_on_previous_text"] is False


def test_temperature_fallback_ladder_is_disabled():
    """The default ladder retries a failed decode at rising temperature —
    how silence becomes a fluent invented sentence."""
    assert _transcribe_kwargs()["temperature"] == 0.0


def test_no_speech_segments_are_dropped():
    kwargs = _transcribe_kwargs()
    assert kwargs["no_speech_threshold"] == 0.5


def test_repetitive_output_is_rejected_by_compression_ratio():
    kwargs = _transcribe_kwargs()
    assert kwargs["compression_ratio_threshold"] == 2.4


def test_vad_and_accuracy_settings_are_still_intact():
    """The guards must not have cost us the VAD or the vocabulary bias."""
    kwargs = _transcribe_kwargs()
    assert kwargs["vad_filter"] is True
    assert kwargs["beam_size"] == 5
    assert kwargs["initial_prompt"] == "baymax. shivam, boss."


@pytest.mark.parametrize("guard", [
    "condition_on_previous_text",
    "temperature",
    "no_speech_threshold",
    "compression_ratio_threshold",
])
def test_active_engine_is_not_missing_a_guard_the_other_engine_has(guard):
    """The original bug in one assertion: the two engines had drifted, and
    the WEAKER-configured one was the one actually running."""
    assert guard in _transcribe_kwargs()
