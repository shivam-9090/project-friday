from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from threading import Event
from unittest.mock import MagicMock, patch

import numpy as np

# Add backend and workspace root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))
sys.path.append(str(ROOT_DIR))

from friday.audio import Microphone, _PartialDispatcher


def test_dispatch_does_not_block_the_caller():
    # Simulates a slow STT transcribe() call — the caller (the VAD/audio
    # draining loop) must get control back immediately regardless.
    started = Event()

    def slow_fn():
        started.set()
        time.sleep(0.3)

    d = _PartialDispatcher(slow_fn)
    t0 = time.perf_counter()
    fired = d.dispatch()
    elapsed = time.perf_counter() - t0

    assert fired is True
    assert elapsed < 0.05, "dispatch() must return almost instantly, not wait for fn()"
    assert started.wait(timeout=1.0), "the background thread should still actually run fn()"


def test_overlapping_calls_are_dropped_not_queued():
    # While one call is still "transcribing", rapid-fire partials (one every
    # ~320ms of new audio, same as _record_silero) must be dropped rather than
    # piling up more concurrent transcribe() calls or queueing work.
    call_count = 0
    release = Event()

    def slow_fn():
        nonlocal call_count
        call_count += 1
        release.wait(timeout=2.0)

    d = _PartialDispatcher(slow_fn)
    fired_first = d.dispatch()
    # Hammer it with more calls while the first is still "in flight".
    fired_more = [d.dispatch() for _ in range(20)]

    assert fired_first is True
    assert all(f is False for f in fired_more), "overlapping dispatches must be dropped, not queued"
    assert call_count == 1

    release.set()  # let the in-flight call finish


def test_dispatch_can_fire_again_after_previous_call_completes():
    call_count = 0
    done = Event()

    def fast_fn():
        nonlocal call_count
        call_count += 1
        done.set()

    d = _PartialDispatcher(fast_fn)
    assert d.dispatch() is True
    assert done.wait(timeout=1.0)
    time.sleep(0.02)  # let _busy.clear() in the finally block actually run

    done.clear()
    assert d.dispatch() is True, "dispatcher must not stay permanently busy after a call finishes"
    assert done.wait(timeout=1.0)
    assert call_count == 2


def _make_energy_mic(silence_seconds: float = 0.05) -> Microphone:
    cfg = MagicMock()
    cfg.audio.sample_rate = 1000        # tiny sr -> tiny blocks -> a fast test
    cfg.audio.silence_rms = 0.05
    cfg.audio.silence_seconds = silence_seconds
    cfg.audio.max_seconds = 3.0
    cfg.audio.min_seconds = 0.0
    cfg.audio.vad = "energy"            # force the fallback path, skip silero entirely
    cfg.audio.vad_threshold = 0.6
    cfg.audio.idle_timeout = 1.5
    return Microphone(cfg)


class _FakeInputStream:
    """Stands in for sd.InputStream: captures the real callback and lets a
    background thread feed synthetic frames into it, instead of touching
    actual audio hardware."""

    def __init__(self, *args, **kwargs):
        self._callback = kwargs["callback"]
        self._stop = threading.Event()

    def start(self):
        """The real sd.InputStream is started explicitly; the shared capture
        stream (P1.2.1) owns it for the process rather than wrapping each turn
        in a `with` block."""
        block = 30  # matches Microphone.block for sample_rate=1000

        def feed():
            loud = np.ones((block, 1), dtype="float32") * 0.5
            quiet = np.zeros((block, 1), dtype="float32")
            # enough loud frames to trigger "started" and a couple of on_partial fires
            for _ in range(25):
                if self._stop.is_set():
                    return
                self._callback(loud, block, None, None)
                time.sleep(0.001)
            # then quiet long enough to cross silence_seconds and end the utterance
            for _ in range(20):
                if self._stop.is_set():
                    return
                self._callback(quiet, block, None, None)
                time.sleep(0.001)

        threading.Thread(target=feed, daemon=True).start()

    def stop(self):
        self._stop.set()

    def close(self):
        self._stop.set()


def test_record_energy_fallback_also_fires_on_partial():
    # Regression test: record_utterance() used to call self._record_energy()
    # with NO on_partial at all, so falling back to energy-mode VAD (e.g.
    # silero failed to load) silently disabled semantic barge-in detection
    # during capture. Energy mode must fire on_partial just like silero mode.
    mic = _make_energy_mic()
    partial_calls: list[int] = []

    def on_partial(buf):
        partial_calls.append(len(buf))

    fake_sd = MagicMock()
    fake_sd.InputStream = _FakeInputStream
    with patch("friday.audio._sounddevice", return_value=fake_sd):
        audio = mic.record_utterance(on_partial=on_partial)

    assert audio is not None
    assert len(partial_calls) >= 1, "energy-mode fallback must call on_partial during capture"
    # each partial call gets the growing buffer-so-far, not a fixed-size chunk
    assert partial_calls == sorted(partial_calls)


def test_exception_in_callback_does_not_leave_dispatcher_stuck_busy():
    def boom():
        raise RuntimeError("simulated transcribe() failure")

    d = _PartialDispatcher(boom)
    assert d.dispatch() is True
    # give the background thread a moment to run, hit the exception, and clear _busy
    for _ in range(50):
        if not d._busy.is_set():
            break
        time.sleep(0.02)
    assert not d._busy.is_set(), "an exception in the callback must not permanently wedge the dispatcher"
