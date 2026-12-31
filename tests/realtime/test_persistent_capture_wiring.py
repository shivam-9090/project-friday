"""P1.2.1 — the shared device is actually the one the voice loop uses.

`test_capture.py` proves the CaptureStream keeps a device open. This proves
nothing else opens one, which is the half that was actually broken: three
classes each called `sd.InputStream` for themselves, so a turn opened the
microphone up to three times no matter how good any one of them was.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "tests"))

from conftest import scripted_capture  # noqa: E402
from friday import audio as audio_module  # noqa: E402
from friday_core.realtime.capture import capture_stream  # noqa: E402

AUDIO_SRC = (ROOT / "backend" / "friday" / "audio.py").read_text()


# ── nothing opens the device for itself ─────────────────────────────────────

def test_only_the_shared_stream_opens_an_input_stream():
    """A second `sd.InputStream` anywhere is a second open on the same device
    — the thing P1.2.1 exists to eliminate."""
    # `return sd.InputStream(` — the call, not the prose about it.
    opens = re.findall(r"^\s*(?:return |\w+ = )sd\.InputStream\(", AUDIO_SRC,
                       re.MULTILINE)

    assert len(opens) == 1, f"{len(opens)} places open the capture device"


def test_the_one_open_is_inside_the_shared_factory():
    factory = AUDIO_SRC[AUDIO_SRC.index("def _open_input_stream"):]
    factory = factory[:factory.index("\ndef ", 10)]

    assert "sd.InputStream" in factory


@pytest.mark.parametrize("consumer", [
    "_record_silero", "_record_energy",
])
def test_the_recorder_subscribes_rather_than_opening(consumer):
    body = AUDIO_SRC[AUDIO_SRC.index(f"def {consumer}"):]
    body = body[:body.index("\n    def ", 10)]

    assert "shared_capture(self.cfg).subscribe" in body
    assert "sd.InputStream" not in body


def test_the_barge_monitor_and_think_listener_subscribe_too():
    """They shared the device with the recorder by taking turns opening it,
    and the handover was a close followed by an open — a window in which a
    real interruption landed on no open stream at all."""
    for cls in ("class ThinkListener", "class BargeMonitor"):
        body = AUDIO_SRC[AUDIO_SRC.index(cls):]
        body = body[:body.index("\nclass ", 10)] if "\nclass " in body[10:] else body

        assert "subscribe(" in body, f"{cls} does not use the shared device"
        assert "sd.InputStream" not in body


# ── the device survives a turn ──────────────────────────────────────────────

def _mic(vad="energy", sample_rate=16000):
    from unittest.mock import MagicMock

    from friday.audio import Microphone

    cfg = MagicMock()
    cfg.audio.sample_rate = sample_rate
    cfg.audio.silence_rms = 0.01
    cfg.audio.silence_seconds = 0.2
    cfg.audio.max_seconds = 4.0
    cfg.audio.min_seconds = 0.05
    cfg.audio.vad = vad
    cfg.audio.preroll_seconds = 0.1
    cfg.audio.idle_timeout = 1.0
    cfg.audio.turn_detection.enabled = False
    return Microphone(cfg)


def _speech_then_silence(block, loud=12, quiet=20):
    return ([np.full((block, 1), 0.5, dtype="float32")] * loud
            + [np.zeros((block, 1), dtype="float32")] * quiet)


def test_a_recorded_turn_leaves_the_device_open():
    """The whole point. `record_utterance` returning used to close the
    microphone, so the room went unheard until the next call reopened it."""
    mic = _mic()
    stream = scripted_capture(_speech_then_silence(mic.block),
                              sample_rate=mic.sr, blocksize=mic.block)

    audio = mic._record_energy()

    assert audio is not None
    assert stream.stats.opens == 1
    assert stream.stats.recreations == 0


def test_the_recorder_detaches_but_does_not_close():
    mic = _mic()
    scripted_capture(_speech_then_silence(mic.block),
                     sample_rate=mic.sr, blocksize=mic.block)

    mic._record_energy()

    assert capture_stream().stats.subscribers == 0


# ── a dead device must not hang the voice loop ──────────────────────────────

def test_a_device_that_stops_delivering_ends_the_recording():
    """The old loop blocked on `q.get()` with no timeout. A microphone taken
    by another process, suspended, or unplugged left the voice loop wedged
    with nothing in the logs to say why."""
    mic = _mic()
    scripted_capture([], sample_rate=mic.sr, blocksize=mic.block)

    assert mic._record_energy() is None       # returns, rather than hanging


def test_the_silent_tick_is_short_enough_to_notice_a_dead_device():
    """A tick longer than the idle timeout would make the timeout
    unreachable."""
    assert audio_module.SILENT_TICK_SECONDS <= 0.5


# ── telemetry ───────────────────────────────────────────────────────────────

def test_the_counters_ride_out_on_the_capture_span():
    """The criterion is "counter in telemetry = 0", and the process that owns
    the microphone is not the process that serves the dashboard."""
    source = (ROOT / "backend" / "friday" / "assistant.py").read_text()

    assert "mic_recreations=" in source
    assert "cap.set(mic_opens=" in source


def test_the_api_reads_the_counters_from_spans():
    source = (ROOT / "apps" / "api" / "main.py").read_text()

    assert '"microphone"' in source
    assert 'sp.attributes.get("mic_recreations")' in source


def test_the_doctor_reports_recreations():
    from friday_core.observability.doctor import capture_health, capture_lines

    assert capture_health() == {"open": False, "installed": False}
    assert "not opened" in capture_lines()[-1]


def test_the_doctor_flags_a_recreation_rather_than_burying_it():
    from friday_core.observability.doctor import capture_lines

    stream = scripted_capture([], blocksize=512)
    stream.open()
    stream.reopen("device went away")

    text = "\n".join(capture_lines())

    assert "Recreations     1" in text
    assert "audio was lost here" in text
    assert "device went away" in text


def test_a_clean_session_reports_zero_recreations():
    from friday_core.observability.doctor import capture_lines

    scripted_capture([], blocksize=512).open()

    text = "\n".join(capture_lines())

    assert "Recreations     0" in text
    assert "audio was lost" not in text


# ── config ──────────────────────────────────────────────────────────────────

def test_the_shipped_config_describes_the_shared_device():
    import yaml

    cfg = yaml.safe_load((ROOT / "backend" / "config.yaml").read_text())["audio"]

    assert cfg["capture_blocksize"] == 512
    assert cfg["capture_history_seconds"] > 0
    assert cfg["capture_queue_frames"] > 0
