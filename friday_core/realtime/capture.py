"""One microphone, opened once, shared by everyone who needs it.

P1.2.1 of plan.exucation.md, implementing `first.talk.md` §2.

    Acceptance: 20-turn conversation with zero microphone recreations.

Today a single turn opens the capture device up to three times. `Microphone`
opens one `sd.InputStream` per `record_utterance()` call and closes it when the
utterance ends; `BargeMonitor` opens its own while FRIDAY speaks; `ThinkListener`
opens a third during the think window. They are opened and closed in sequence
around every turn, on the same physical device.

Three things follow from that, and all three are bugs the project has already
paid for:

**Audio between turns does not exist.** The device is shut while she is
speaking and while the answer is being generated, so the moment a turn ends the
microphone is deaf until the next `record_utterance()` finishes opening it. The
pre-roll buffer (P1.2.2) can only hold back audio that was captured — it cannot
recover audio from a closed device. A user who starts talking as she finishes
loses the beginning of the sentence, which is exactly when people talk.

**Opening costs real time.** ALSA/PortAudio device setup is tens to hundreds of
milliseconds, paid at the front of every turn, in the latency budget that
`first.talk.md` measures in hundreds of milliseconds total.

**Two owners of one device fight.** The barge monitor and the recorder both
want the microphone, and the handover between them is a close followed by an
open — a window where a real interruption lands on no open stream at all.

So this owns the device: opened once, kept open, fanned out to any number of
subscribers. Turns subscribe and unsubscribe; the stream does not notice.

**The audio callback must never block.** It runs on a realtime thread, and a
slow consumer that stalls it produces dropouts in the capture itself. Each
subscriber therefore gets a bounded queue and drops its OWN frames when it
falls behind — visibly, counted, never silently, and never at the expense of
another subscriber or of the device.

**Rolling history is the point, not a bonus.** Because the stream never closes,
the last couple of seconds of room audio always exist. A subscriber that joins
mid-conversation can ask for what it missed, so the first word of "friday,
what's the..." is available even though nothing was recording when it was
spoken.
"""
from __future__ import annotations

import math
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class CaptureStats:
    """What actually happened to the device — the acceptance evidence."""

    #: Times the capture device was opened over the process lifetime.
    opens: int = 0
    #: Opens beyond the first. **This is the number the acceptance criterion
    #: asks for, and it must be 0 across a 20-turn conversation.**
    recreations: int = 0
    #: Subscribers attached right now.
    subscribers: int = 0
    #: Frames delivered from the device.
    frames: int = 0
    #: Frames a subscriber missed because it could not keep up. Attributed to
    #: the subscriber, never to the device.
    dropped: int = 0
    #: Why the device was last reopened, if it ever was.
    last_error: str | None = None
    #: Frames that were EXACTLY zero. A quiet room has a noise floor around
    #: 1e-4; digital silence is 0.0 to the bit. Measured on this machine: the
    #: default input delivered frames at the expected rate with peak
    #: 0.000000, so the device was open, healthy by every counter here, and
    #: deaf. That is indistinguishable from a quiet room unless someone
    #: counts, and it presents to the user as "she never answers me".
    silent_frames: int = 0

    @property
    def silent_ratio(self) -> float:
        return self.silent_frames / self.frames if self.frames else 0.0

    @property
    def deaf(self) -> bool:
        """Whether the device is delivering silence rather than quiet.

        Requires enough frames to be sure: a handful of zero frames at the
        start of a stream is ordinary, and calling a working microphone dead
        is worse than saying nothing.
        """
        return self.frames >= 50 and self.silent_ratio > 0.98

    def as_dict(self) -> dict:
        return {
            "opens": self.opens, "recreations": self.recreations,
            "subscribers": self.subscribers, "frames": self.frames,
            "dropped": self.dropped, "last_error": self.last_error,
            "silent_frames": self.silent_frames,
            "silent_ratio": round(self.silent_ratio, 3), "deaf": self.deaf,
        }


class Subscription:
    """One consumer's view of the shared stream.

    Bounded on purpose. A subscriber that stops reading (a transcription that
    took too long, a thread that went away) must degrade by losing its own
    frames, not by stalling the audio thread for everyone else.
    """

    def __init__(self, stream: "CaptureStream", name: str, maxsize: int):
        #: The stream this reads from. Consumers check `stream.is_open` to tell
        #: "nothing was said" from "the device is gone".
        self.stream = stream
        self._stream = stream
        self.name = name
        self._q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=maxsize)
        self.dropped = 0
        self.closed = False

    # ── producer side (audio thread — must not block) ───────────────────────
    def offer(self, chunk: np.ndarray) -> None:
        try:
            self._q.put_nowait(chunk)
        except queue.Full:
            self.dropped += 1
            self._stream.stats.dropped += 1

    # ── consumer side ───────────────────────────────────────────────────────
    def read(self, timeout: float | None = 1.0) -> np.ndarray | None:
        """Next frame, or None if none arrived within `timeout`."""
        try:
            return self._q.get(timeout=timeout)
        except queue.Empty:
            return None

    def drain(self) -> list[np.ndarray]:
        """Everything queued right now, without waiting."""
        out = []
        while True:
            try:
                out.append(self._q.get_nowait())
            except queue.Empty:
                return out

    @property
    def pending(self) -> int:
        return self._q.qsize()

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self._stream._detach(self)

    def __enter__(self) -> "Subscription":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class CaptureStream:
    """The process's single microphone.

    `open_stream` is injected so this is testable without a sound card, and so
    the LiveKit path can supply its own source without changing any consumer.
    It is called as `open_stream(samplerate, blocksize, channels, callback)`
    and must return an object with `start()`/`stop()`/`close()`.
    """

    def __init__(self, *, sample_rate: int = 16000, blocksize: int = 512,
                 history_seconds: float = 2.0, queue_frames: int = 64,
                 open_stream=None):
        self.sample_rate = int(sample_rate)
        self.blocksize = int(blocksize)
        self.queue_frames = int(queue_frames)
        self.stats = CaptureStats()

        frames = max(1, math.ceil(history_seconds * self.sample_rate / self.blocksize))
        # deque append/popleft are atomic, so the audio thread writes history
        # without taking a lock.
        self._history: deque[np.ndarray] = deque(maxlen=frames)
        self._history_seconds = float(history_seconds)

        self._open_stream = open_stream or _default_open_stream
        self._stream = None
        self._lock = threading.RLock()
        # Swapped wholesale rather than mutated, so the audio callback iterates
        # a snapshot and never waits on the lock.
        self._subs: tuple[Subscription, ...] = ()
        self._started_at: float | None = None

    # ── the device ──────────────────────────────────────────────────────────
    @property
    def is_open(self) -> bool:
        return self._stream is not None

    def open(self) -> None:
        """Open the device if it is not already open. Idempotent — that is the
        entire point of the class."""
        with self._lock:
            if self._stream is not None:
                return
            self._stream = self._open_stream(
                samplerate=self.sample_rate, blocksize=self.blocksize,
                channels=1, callback=self._on_audio)
            self._stream.start()
            self.stats.opens += 1
            if self.stats.opens > 1:
                self.stats.recreations += 1
            self._started_at = time.time()

    def close(self) -> None:
        """Release the device. Deliberately NOT called at the end of a turn."""
        with self._lock:
            stream, self._stream = self._stream, None
            self._started_at = None
        if stream is not None:
            try:
                stream.stop()
            finally:
                try:
                    stream.close()
                except Exception:  # noqa: BLE001
                    pass

    def reopen(self, reason: str) -> None:
        """Recover from a device fault. Counted, with the reason recorded — a
        recreation that nobody can explain is the failure this class exists to
        make visible."""
        self.stats.last_error = reason
        self.close()
        self.open()

    # ── the audio thread ────────────────────────────────────────────────────
    def _on_audio(self, indata, frames=None, time_info=None, status=None) -> None:
        chunk = np.asarray(indata)
        if chunk.ndim > 1:
            chunk = chunk[:, 0]
        chunk = chunk.astype("float32", copy=True)

        self.stats.frames += 1
        # Exactly zero, not merely quiet. One comparison per frame on an array
        # that is already in cache.
        if not chunk.any():
            self.stats.silent_frames += 1
        self._history.append(chunk)
        for sub in self._subs:          # snapshot; no lock on this thread
            sub.offer(chunk)

    # ── subscribers ─────────────────────────────────────────────────────────
    def subscribe(self, name: str = "", *, with_history: float = 0.0) -> Subscription:
        """Attach a consumer, opening the device only if it is not already open.

        `with_history` pre-loads the subscription with that many seconds of
        already-captured audio — what the room sounded like *before* anyone
        asked to record. Only possible because the stream stayed open.
        """
        sub = Subscription(self, name or "anonymous", self.queue_frames)
        if with_history > 0:
            for chunk in self.history(with_history):
                sub.offer(chunk)
        with self._lock:
            self._subs = self._subs + (sub,)
            self.stats.subscribers = len(self._subs)
        self.open()
        return sub

    def _detach(self, sub: Subscription) -> None:
        with self._lock:
            self._subs = tuple(s for s in self._subs if s is not sub)
            self.stats.subscribers = len(self._subs)
        # The device stays open. Closing here would recreate it next turn,
        # which is the whole bug.

    def history(self, seconds: float | None = None) -> list[np.ndarray]:
        """The most recent captured frames, oldest first."""
        chunks = list(self._history)
        if seconds is None:
            return chunks
        wanted = max(1, math.ceil(seconds * self.sample_rate / self.blocksize))
        return chunks[-wanted:]

    def history_audio(self, seconds: float | None = None) -> np.ndarray:
        chunks = self.history(seconds)
        if not chunks:
            return np.zeros(0, dtype="float32")
        return np.concatenate(chunks).astype("float32")


def _default_open_stream(*, samplerate: int, blocksize: int, channels: int,
                         callback):  # pragma: no cover - needs a sound card
    import sounddevice as sd

    def _cb(indata, frames, time_info, status):
        callback(indata, frames, time_info, status)

    return sd.InputStream(samplerate=samplerate, blocksize=blocksize,
                          channels=channels, dtype="float32", callback=_cb)


# ── the process-wide instance ───────────────────────────────────────────────
# One device, one owner. Mirrors DECISION-4 (one authoritative runtime per
# process): a second CaptureStream would be a second `sd.InputStream`, which is
# the thing this module exists to prevent.
_STREAM: CaptureStream | None = None
_STREAM_LOCK = threading.Lock()


def capture_stream() -> CaptureStream | None:
    return _STREAM


def install(stream: CaptureStream) -> CaptureStream:
    global _STREAM
    with _STREAM_LOCK:
        if _STREAM is not None and _STREAM is not stream:
            _STREAM.close()
        _STREAM = stream
    return stream


def reset() -> None:
    global _STREAM
    with _STREAM_LOCK:
        if _STREAM is not None:
            _STREAM.close()
        _STREAM = None


def from_config(cfg, open_stream=None) -> CaptureStream:
    audio = getattr(cfg, "audio", None)

    def _num(name, default, cast=float):
        try:
            return cast(getattr(audio, name, default))
        except (TypeError, ValueError):
            return default

    sr = _num("sample_rate", 16000, int)
    return CaptureStream(
        sample_rate=sr,
        blocksize=_num("capture_blocksize", 512, int),
        history_seconds=_num("capture_history_seconds", 2.0),
        queue_frames=_num("capture_queue_frames", 64, int),
        open_stream=open_stream,
    )
