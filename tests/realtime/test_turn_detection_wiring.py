"""P1.2.3 wiring — the capture loop asks the detector, not a stopwatch.

Building the detector is not the same as using it. This drives the REAL
_record_silero loop with scripted VAD events and asserts that a VAD
end-of-speech event is now treated as a QUESTION rather than a conclusion:

    "i think first we should change the"   [VAD says: ended]  -> keep listening
    "...mobile architecture."              [VAD says: ended]  -> commit

The subtle correctness point is the starting silence. silero's VADIterator is
configured with min_silence_duration_ms = silence_seconds, so by the time an
"end" event fires that much quiet has ALREADY passed. Starting the detector's
count at zero would silently double every wait.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "backend"))

from friday import audio as audio_module  # noqa: E402
from friday.audio import Microphone  # noqa: E402


class _FakeStream:
    def __init__(self, chunks):
        self._chunks = list(chunks)
        self._i = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, n):
        raise NotImplementedError


def _mic(**overrides):
    cfg = MagicMock()
    cfg.audio.sample_rate = 16000
    cfg.audio.silence_rms = 0.01
    cfg.audio.silence_seconds = 0.45
    cfg.audio.max_seconds = 30
    cfg.audio.min_seconds = 0.1
    cfg.audio.vad = "energy"          # skip loading the real silero model
    cfg.audio.preroll_seconds = 0.4
    cfg.audio.turn_detection.enabled = overrides.get("enabled", True)
    cfg.audio.turn_detection.soft_pause_seconds = 0.45
    cfg.audio.turn_detection.hard_pause_seconds = 1.2
    cfg.audio.turn_detection.commit_threshold = 0.6
    cfg.audio.turn_detection.linguistic_weight = 0.6
    cfg.audio.turn_detection.max_wait_seconds = overrides.get("max_wait", 3.0)
    return Microphone(cfg)


def _run_silero(mic, events, transcript):
    """Drive _record_silero with scripted VAD events.

    `events` is one entry per chunk: None, {"start": ...} or {"end": ...}.
    """
    chunk = np.zeros(mic._silero_chunk if hasattr(mic, "_silero_chunk") else 512,
                     dtype=np.float32)
    mic._silero_chunk = 512
    mic._vad = MagicMock()
    mic._vad.side_effect = list(events) + [None] * 200

    from conftest import scripted_capture

    # The recorder subscribes to the one shared device (P1.2.1) rather than
    # opening its own stream, so the scripted audio is fed through that.
    scripted_capture([chunk.reshape(-1, 1)] * (len(events) + 200),
                     sample_rate=mic.sr, blocksize=512)

    dispatcher = MagicMock()
    dispatcher.latest_text = transcript
    dispatcher.dispatch.return_value = True

    def _dispatcher(fn, draft=None):
        # The real dispatcher feeds the draft turn (P1.3.1); the detector reads
        # the draft, not the dispatcher. Seeding it here keeps the test
        # deterministic instead of racing a background transcription thread.
        if draft is not None:
            draft.revise(transcript)
        return dispatcher

    with patch.object(audio_module, "_PartialDispatcher", _dispatcher), \
         patch("torch.from_numpy", lambda x: x):
        return mic._record_silero(on_partial=lambda a: transcript)


def _chunks_until_commit(mic, transcript, events):
    audio = _run_silero(mic, events, transcript)
    return audio


# ── the wiring ──────────────────────────────────────────────────────────────

def test_an_end_event_on_a_dangling_sentence_does_not_stop_capture():
    """The canonical case, through the real loop: VAD says finished, the words
    say otherwise, so recording continues."""
    mic = _mic()
    # start speaking, then VAD reports end almost immediately
    events = [{"start": 0}] + [None] * 3 + [{"end": 1}]

    audio = _run_silero(mic, events, "i think first we should change the")

    # 3s ceiling at 32ms/chunk means it keeps going for ~90 chunks rather than
    # stopping at the end event.
    assert audio is not None
    assert len(audio) / mic.sr > 1.0, "capture stopped at the VAD end event"


def test_an_end_event_on_a_finished_sentence_stops_promptly():
    mic = _mic()
    events = [{"start": 0}] + [None] * 3 + [{"end": 1}]

    audio = _run_silero(mic, events, "check whether docker is running.")

    assert audio is not None
    assert len(audio) / mic.sr < 0.5, "a finished sentence should commit at once"


def test_resumed_speech_cancels_a_pending_end():
    """possible_end -> speech, the state the session machine models."""
    mic = _mic()
    events = ([{"start": 0}] + [None] * 2 + [{"end": 1}] + [None] * 2
              + [{"start": 2}] + [None] * 5 + [{"end": 3}])

    audio = _run_silero(mic, events, "check whether docker is running.")

    assert audio is not None


def test_the_stopwatch_can_be_restored_by_config():
    """An escape hatch, because a new endpointing rule is exactly the kind of
    change that can feel wrong in a way tests do not capture."""
    mic = _mic(enabled=False)
    events = [{"start": 0}] + [None] * 3 + [{"end": 1}]

    audio = _run_silero(mic, events, "i think first we should change the")

    assert audio is not None
    assert len(audio) / mic.sr < 0.5, "stopwatch mode should stop at the end event"


def test_the_ceiling_still_ends_an_abandoned_sentence():
    mic = _mic(max_wait=1.0)
    events = [{"start": 0}] + [None] * 3 + [{"end": 1}]

    audio = _run_silero(mic, events, "i was going to ask about the")

    assert audio is not None
    assert len(audio) / mic.sr < 2.0, "the ceiling did not fire"


# ── the double-wait bug this could easily have had ──────────────────────────

def test_the_detector_is_told_the_silence_that_already_elapsed():
    """VADIterator is built with min_silence_duration_ms = silence_seconds, so
    an "end" event means that much quiet has ALREADY passed. Counting from
    zero would double every wait, and nothing would look broken — it would
    just feel sluggish."""
    source = (ROOT / "backend" / "friday" / "audio.py").read_text()
    start = source.index("if evt and \"end\" in evt:")
    section = source[start:start + 900]

    assert "pending_silence = self.silence_seconds" in section
    assert "pending_silence = 0" not in section


def test_the_partial_transcript_reaches_the_detector():
    """Without it the detector has no words and degrades to a stopwatch with
    extra steps. It now reads the draft turn (P1.3.1) rather than a bare
    string on the dispatcher."""
    source = (ROOT / "backend" / "friday" / "audio.py").read_text()

    assert "transcript=draft.text" in source


def test_the_partial_callback_returns_its_text():
    source = (ROOT / "backend" / "friday" / "assistant.py").read_text()
    start = source.index("def _on_partial")
    section = source[start:start + 1200]

    assert "return partial_text" in section
