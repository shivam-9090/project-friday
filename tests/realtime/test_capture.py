"""P1.2.1 — the microphone is opened once, not once per turn.

Acceptance criterion from plan.exucation.md:

    20-turn conversation with zero microphone recreations (counter in
    telemetry = 0).

The number is the deliverable, so `test_twenty_turns_open_the_device_once`
below is written as the literal criterion rather than as a proxy for it.

What the counter is really measuring: today a turn opens the capture device up
to three times (recorder, barge monitor, think listener), which means the
microphone is CLOSED while she speaks and while the answer is generated. The
pre-roll buffer cannot recover audio from a closed device, so a user who starts
talking as she finishes loses the start of the sentence — and that is when
people talk.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from friday_core.realtime.capture import (  # noqa: E402
    CaptureStats, CaptureStream, Subscription, capture_stream, from_config,
    install, reset)


class FakeDevice:
    """A sound card that counts how many times it was opened."""

    opens = 0

    def __init__(self, samplerate, blocksize, channels, callback):
        FakeDevice.opens += 1
        self.callback = callback
        self.blocksize = blocksize
        self.started = False
        self.stopped = False
        self.closed = False
        self.fail_on_start = False

    def start(self):
        if self.fail_on_start:
            raise RuntimeError("device busy")
        self.started = True

    def stop(self):
        self.stopped = True

    def close(self):
        self.closed = True

    # test-side: push audio as the driver would. The per-frame ramp exists so
    # ordering tests can tell frames apart; `constant` turns it off, which is
    # what a silence test needs — a ramp starting at zero is silent for
    # exactly one frame.
    def emit(self, n=1, value=0.1, constant=False):
        for i in range(n):
            level = value if constant else value + i * 1e-3
            frame = np.full((self.blocksize, 1), level, dtype="float32")
            self.callback(frame, self.blocksize, None, None)


@pytest.fixture
def device_factory():
    FakeDevice.opens = 0
    made: list[FakeDevice] = []

    def factory(*, samplerate, blocksize, channels, callback):
        dev = FakeDevice(samplerate, blocksize, channels, callback)
        made.append(dev)
        return dev

    factory.made = made  # type: ignore[attr-defined]
    yield factory
    reset()


def _stream(device_factory, **kw) -> CaptureStream:
    kw.setdefault("blocksize", 512)
    kw.setdefault("sample_rate", 16000)
    return CaptureStream(open_stream=device_factory, **kw)


# ── the acceptance criterion ────────────────────────────────────────────────

def test_twenty_turns_open_the_device_once(device_factory):
    """The literal criterion: 20 turns, recreations == 0."""
    stream = _stream(device_factory)
    device = None

    for turn in range(20):
        with stream.subscribe(f"turn-{turn}") as sub:
            device = device_factory.made[0]
            device.emit(3)
            assert sub.drain(), f"turn {turn} captured nothing"
        # between turns nobody is subscribed — she is speaking, or thinking
        device.emit(2)

    assert stream.stats.opens == 1
    assert stream.stats.recreations == 0, stream.stats.as_dict()
    assert FakeDevice.opens == 1


def test_the_device_stays_open_between_turns(device_factory):
    """The reason the counter matters. A closed device cannot be pre-rolled."""
    stream = _stream(device_factory)

    stream.subscribe("turn-1").close()

    assert stream.is_open is True
    assert device_factory.made[0].closed is False


def test_audio_between_turns_is_still_captured(device_factory):
    """What the old design threw away: the user starting to talk while she is
    still speaking, before anything asked to record."""
    stream = _stream(device_factory, history_seconds=2.0)
    stream.open()
    device = device_factory.made[0]

    device.emit(5)                       # spoken while nobody was recording
    sub = stream.subscribe("next turn", with_history=2.0)

    assert len(sub.drain()) == 5


def test_the_recorder_and_the_barge_monitor_share_one_device(device_factory):
    """They used to open the microphone twice, and the handover between them
    was a close followed by an open — a window where a real interruption
    landed on no open stream at all."""
    stream = _stream(device_factory)

    with stream.subscribe("recorder") as recorder, \
         stream.subscribe("barge") as barge:
        device_factory.made[0].emit(4)

        assert len(recorder.drain()) == 4
        assert len(barge.drain()) == 4

    assert stream.stats.opens == 1


# ── fan-out ─────────────────────────────────────────────────────────────────

def test_every_subscriber_gets_every_frame(device_factory):
    stream = _stream(device_factory)
    subs = [stream.subscribe(f"s{i}") for i in range(4)]

    device_factory.made[0].emit(6)

    for sub in subs:
        assert len(sub.drain()) == 6


def test_subscribers_have_independent_queues(device_factory):
    """One consumer reading must not consume another's audio."""
    stream = _stream(device_factory)
    a = stream.subscribe("a")
    b = stream.subscribe("b")

    device_factory.made[0].emit(3)
    a.drain()

    assert len(b.drain()) == 3


def test_a_closed_subscription_stops_receiving(device_factory):
    stream = _stream(device_factory)
    a = stream.subscribe("a")
    b = stream.subscribe("b")
    a.close()

    device_factory.made[0].emit(2)

    assert a.drain() == []
    assert len(b.drain()) == 2


def test_closing_twice_is_harmless(device_factory):
    stream = _stream(device_factory)
    sub = stream.subscribe("a")

    sub.close()
    sub.close()

    assert stream.stats.subscribers == 0


def test_subscriber_count_is_reported(device_factory):
    stream = _stream(device_factory)
    a, b = stream.subscribe("a"), stream.subscribe("b")

    assert stream.stats.subscribers == 2
    a.close()
    assert stream.stats.subscribers == 1
    b.close()
    assert stream.stats.subscribers == 0


# ── the audio thread must never block ───────────────────────────────────────

def test_a_slow_subscriber_drops_its_own_frames_and_nobody_elses(device_factory):
    """The callback runs on a realtime thread. A consumer that stalls it
    produces dropouts in the capture itself, so a subscriber that falls behind
    loses ITS frames — counted, not silently."""
    stream = _stream(device_factory, queue_frames=4)
    slow = stream.subscribe("slow")
    fast = stream.subscribe("fast")

    for _ in range(10):
        device_factory.made[0].emit(1)
        fast.drain()                     # keeping up, as a healthy consumer does

    assert slow.pending == 4
    assert slow.dropped == 6
    assert fast.dropped == 0, "a slow subscriber cost a healthy one its audio"
    assert stream.stats.dropped == 6


def test_the_callback_never_raises_when_a_queue_is_full(device_factory):
    stream = _stream(device_factory, queue_frames=1)
    stream.subscribe("slow")

    device_factory.made[0].emit(50)      # must not raise

    assert stream.stats.frames == 50


def test_the_callback_does_not_wait_on_the_subscribe_lock(device_factory):
    """Subscribing takes a lock; the audio thread must not. If it did, a
    subscribe during playback would stall capture."""
    stream = _stream(device_factory)
    stream.open()
    device = device_factory.made[0]
    delivered = threading.Event()

    def emit():
        device.emit(1)
        delivered.set()

    with stream._lock:                    # hold it while audio arrives
        threading.Thread(target=emit, daemon=True).start()
        assert delivered.wait(2.0), "the audio callback blocked on the lock"


# ── history ─────────────────────────────────────────────────────────────────

def test_history_is_bounded(device_factory):
    stream = _stream(device_factory, sample_rate=16000, blocksize=512,
                     history_seconds=0.1)     # ceil(0.1*16000/512) = 4 frames
    stream.open()

    device_factory.made[0].emit(20)

    assert len(stream.history()) == 4


def test_history_returns_the_most_recent_audio_oldest_first(device_factory):
    stream = _stream(device_factory, history_seconds=1.0)
    stream.open()
    device_factory.made[0].emit(3)

    chunks = stream.history()

    assert chunks[0][0] < chunks[-1][0]


def test_history_audio_is_a_single_array(device_factory):
    stream = _stream(device_factory, blocksize=512, history_seconds=1.0)
    stream.open()
    device_factory.made[0].emit(3)

    audio = stream.history_audio()

    assert audio.shape == (1536,)
    assert audio.dtype == np.float32


def test_history_of_an_idle_stream_is_empty_not_an_error(device_factory):
    stream = _stream(device_factory)

    assert stream.history_audio().shape == (0,)


def test_requesting_more_history_than_exists_returns_what_there_is(device_factory):
    stream = _stream(device_factory, history_seconds=5.0)
    stream.open()
    device_factory.made[0].emit(2)

    assert len(stream.history(5.0)) == 2


# ── opening and closing ─────────────────────────────────────────────────────

def test_open_is_idempotent(device_factory):
    stream = _stream(device_factory)

    stream.open()
    stream.open()
    stream.open()

    assert stream.stats.opens == 1


def test_reopening_after_a_fault_is_counted_and_explained(device_factory):
    """A recreation is not forbidden — an unexplained one is. If the device
    genuinely faults, the counter must show it and say why."""
    stream = _stream(device_factory)
    stream.open()

    stream.reopen("ALSA reported a stream error")

    assert stream.stats.opens == 2
    assert stream.stats.recreations == 1
    assert stream.stats.last_error == "ALSA reported a stream error"


def test_close_releases_the_device(device_factory):
    stream = _stream(device_factory)
    stream.open()

    stream.close()

    assert stream.is_open is False
    assert device_factory.made[0].stopped is True
    assert device_factory.made[0].closed is True


def test_closing_an_unopened_stream_is_harmless(device_factory):
    _stream(device_factory).close()


def test_a_device_that_fails_to_close_still_releases_the_reference(device_factory):
    stream = _stream(device_factory)
    stream.open()
    device_factory.made[0].close = lambda: (_ for _ in ()).throw(OSError("gone"))

    stream.close()

    assert stream.is_open is False


def test_frames_are_counted(device_factory):
    stream = _stream(device_factory)
    stream.open()

    device_factory.made[0].emit(7)

    assert stream.stats.frames == 7


# ── mono ────────────────────────────────────────────────────────────────────

def test_multichannel_input_is_reduced_to_the_first_channel(device_factory):
    stream = _stream(device_factory)
    sub = stream.subscribe("a")
    stream._on_audio(np.array([[1.0, 9.0], [2.0, 9.0]], dtype="float32"))

    chunk = sub.drain()[0]

    assert chunk.tolist() == [1.0, 2.0]


def test_frames_are_copied_not_aliased(device_factory):
    """sounddevice reuses its buffer. Handing it out unchanged means the frame
    a subscriber holds mutates under it."""
    stream = _stream(device_factory)
    sub = stream.subscribe("a")
    buffer = np.ones((4, 1), dtype="float32")

    stream._on_audio(buffer)
    buffer[:] = 99.0

    assert sub.drain()[0].tolist() == [1.0, 1.0, 1.0, 1.0]


# ── reading ─────────────────────────────────────────────────────────────────

def test_read_returns_none_rather_than_hanging_on_silence(device_factory):
    stream = _stream(device_factory)
    sub = stream.subscribe("a")

    started = time.time()
    assert sub.read(timeout=0.05) is None
    assert time.time() - started < 1.0


def test_read_returns_frames_in_order(device_factory):
    stream = _stream(device_factory)
    sub = stream.subscribe("a")
    device_factory.made[0].emit(3)

    first, second = sub.read(0.1), sub.read(0.1)

    assert first[0] < second[0]


# ── one per process ─────────────────────────────────────────────────────────

def test_installing_a_second_stream_closes_the_first(device_factory):
    """Mirrors DECISION-4. A second CaptureStream is a second InputStream on
    the same device, which is the thing this module exists to prevent."""
    first = _stream(device_factory)
    first.open()
    install(first)

    install(_stream(device_factory))

    assert first.is_open is False


def test_installing_the_same_stream_twice_does_not_close_it(device_factory):
    stream = _stream(device_factory)
    stream.open()
    install(stream)
    install(stream)

    assert stream.is_open is True


def test_reset_releases_the_device(device_factory):
    stream = _stream(device_factory)
    stream.open()
    install(stream)

    reset()

    assert stream.is_open is False
    assert capture_stream() is None


def test_there_is_no_stream_until_one_is_installed(device_factory):
    reset()

    assert capture_stream() is None


# ── config ──────────────────────────────────────────────────────────────────

def test_config_drives_the_stream(device_factory):
    from unittest.mock import MagicMock

    cfg = MagicMock()
    cfg.audio.sample_rate = 16000
    cfg.audio.capture_blocksize = 512
    cfg.audio.capture_history_seconds = 3.0
    cfg.audio.capture_queue_frames = 32

    stream = from_config(cfg, open_stream=device_factory)

    assert stream.sample_rate == 16000
    assert stream.queue_frames == 32
    assert stream._history_seconds == 3.0


def test_a_bad_config_value_falls_back(device_factory):
    from unittest.mock import MagicMock

    cfg = MagicMock()
    cfg.audio.sample_rate = "nonsense"

    assert from_config(cfg, open_stream=device_factory).sample_rate == 16000


def test_stats_serialise_for_telemetry(device_factory):
    """The criterion says "counter in telemetry = 0", so it has to leave the
    process."""
    stream = _stream(device_factory)
    stream.open()

    payload = stream.stats.as_dict()

    assert payload["recreations"] == 0
    assert set(payload) >= {"opens", "recreations", "subscribers", "frames",
                            "dropped"}


# ── silence is not the same as quiet ────────────────────────────────────────

def test_a_device_delivering_digital_silence_is_detectable(device_factory):
    """Found by measuring, not by testing. Every input device on this machine
    returned frames at the expected rate with a peak of exactly 0.000000,
    while the mixer read 100% and unmuted. The stream was open, every counter
    said healthy, and she was deaf — because "are frames arriving" was the
    only question anything asked."""
    stream = _stream(device_factory)
    stream.open()

    device_factory.made[0].emit(60, value=0.0, constant=True)

    assert stream.stats.deaf is True
    assert stream.stats.silent_ratio == 1.0


def test_a_quiet_room_is_not_deaf(device_factory):
    """A room has a noise floor around 1e-4. Digital silence is 0.0 to the
    bit, and the difference is one comparison per frame."""
    stream = _stream(device_factory)
    stream.open()

    device_factory.made[0].emit(60, value=0.0002, constant=True)

    assert stream.stats.deaf is False


def test_a_few_silent_frames_are_not_a_dead_microphone(device_factory):
    """A handful of zero frames at the start of a stream is ordinary, and
    calling a working microphone dead is worse than saying nothing."""
    stream = _stream(device_factory)
    stream.open()

    device_factory.made[0].emit(10, value=0.0, constant=True)

    assert stream.stats.deaf is False


def test_mostly_silent_is_still_deaf(device_factory):
    """Not every frame has to be zero — a dying device is still a dying
    device."""
    stream = _stream(device_factory)
    stream.open()
    device_factory.made[0].emit(99, value=0.0, constant=True)
    device_factory.made[0].emit(1, value=0.5, constant=True)

    assert stream.stats.deaf is True


def test_it_is_reported_for_telemetry(device_factory):
    stream = _stream(device_factory)
    stream.open()
    device_factory.made[0].emit(60, value=0.0, constant=True)

    payload = stream.stats.as_dict()

    assert payload["deaf"] is True
    assert payload["silent_frames"] == 60
