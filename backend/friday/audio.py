"""Microphone capture with smart voice-activity detection.

Two strategies, chosen by `audio.vad` in config:
  * silero  — neural VAD (silero-vad). Distinguishes speech from noise, handles
              natural pauses, pads the start so the first word isn't clipped, and
              endpoints cleanly when you actually stop talking. (default)
  * energy  — simple RMS threshold. Dependency-free fallback.
"""
from __future__ import annotations

import queue
import time
import threading
from collections import deque

from friday_core.realtime.capture import (CaptureStream, capture_stream,
                                          from_config as capture_from_config,
                                          install as install_capture)
from friday_core.realtime.draft import DraftAssembler
from friday_core.realtime.preroll import from_config as preroll_from_config
from friday_core.realtime.turn_detector import TurnSignals
from dataclasses import dataclass

import numpy as np


def _sounddevice():
    """Import PortAudio only when an audio operation actually needs it.

    Importing ``sounddevice`` initializes host audio backends.  That can block
    indefinitely in headless containers or isolated network namespaces while
    PulseAudio tries to connect, even when the caller only imports FRIDAY's
    assistant types.  Keeping the dependency lazy makes non-audio control-plane
    and test processes independent of the host audio route.
    """
    import sounddevice

    return sounddevice

def _open_input_stream(*, samplerate, blocksize, channels, callback):
    """The real capture device, opened through this module's lazy import so a
    faked `sd` in a test still reaches every consumer."""
    sd = _sounddevice()

    def _cb(indata, frames, time_info, status):  # noqa: ANN001
        callback(indata, frames, time_info, status)

    return sd.InputStream(samplerate=samplerate, blocksize=blocksize,
                          channels=channels, dtype="float32", callback=_cb)


def shared_capture(cfg=None) -> CaptureStream:
    """The process's one microphone (P1.2.1).

    Every consumer goes through here. There is no second path that opens
    `sd.InputStream` directly — a fallback would be a second implementation of
    the same thing, drifting, with the weaker one live, which is the shape of
    most bugs this project has had to fix.
    """
    stream = capture_stream()
    if stream is None:
        stream = install_capture(
            capture_from_config(cfg, open_stream=_open_input_stream) if cfg is not None
            else CaptureStream(open_stream=_open_input_stream))
    return stream


#: How long a consumer waits for a frame before being handed a `None` tick.
#: Every consumer loop is bounded by wall time rather than by frames arriving,
#: because a device that goes silent — unplugged, suspended, taken by another
#: process — used to leave the recorder blocked on `q.get()` forever with no
#: timeout and no way out.
SILENT_TICK_SECONDS = 0.25


def _rechunk(source, size: int, *, timeout: float = SILENT_TICK_SECONDS):
    """Yield exactly `size`-sample frames from a subscription.

    Silero requires 512 samples per call and the energy paths assume 30ms, but
    there is only one device now and therefore one blocksize. Rechunking here
    means a consumer's frame size is its own business rather than a global
    constraint that breaks a different consumer when config changes.

    Yields `None` when nothing arrived within `timeout`, so callers can advance
    their own clocks and give up on a dead device instead of hanging.
    """
    buffer = np.zeros(0, dtype="float32")
    while True:
        frame = source.read(timeout=timeout)
        if frame is None:
            if not source.stream.is_open:
                # The device was released. Ending the generator ends every
                # consumer loop at once, rather than leaving threads ticking
                # against hardware that is gone.
                return
            yield None
            continue
        buffer = np.concatenate([buffer, frame]) if buffer.size else frame
        while buffer.size >= size:
            yield buffer[:size]
            buffer = buffer[size:]


PLAYBACK_BUFFER: deque[float] = deque(maxlen=96000)  # Stores speaker loopback reference


@dataclass(frozen=True)
class PlaybackEvidence:
    """Observable facts from one sounddevice output-stream attempt.

    This proves frames were submitted and the stream started/completed (or was
    interrupted). It does not claim acoustic proof at the user's ears, which
    requires a physical loopback measurement.
    """

    output_device: str
    sample_rate: int
    frames: int
    channels: int
    submitted_at: float
    stream_started_at: float | None
    completed_at: float
    interrupted: bool = False

    @property
    def expected_seconds(self) -> float:
        return self.frames / max(float(self.sample_rate), 1.0)

    @property
    def elapsed_seconds(self) -> float:
        return max(0.0, self.completed_at - self.submitted_at)

    @property
    def completed(self) -> bool:
        return not self.interrupted

    def log_summary(self) -> str:
        started = (
            f"{max(0.0, self.stream_started_at - self.submitted_at):.3f}s"
            if self.stream_started_at is not None else "not-observed"
        )
        return (
            f"device={self.output_device!r} frames={self.frames} sr={self.sample_rate} "
            f"channels={self.channels} expected={self.expected_seconds:.3f}s "
            f"stream_start={started} elapsed={self.elapsed_seconds:.3f}s "
            f"interrupted={self.interrupted}"
        )


class _PartialDispatcher:
    """Fires a callback on a background thread and DROPS overlapping calls
    instead of queueing them, so the caller never blocks on how long the
    callback takes. Built for on_partial() during mic capture: that callback
    runs real STT transcription (slow, and it re-transcribes the whole
    utterance-so-far from scratch each time, so it gets slower as the
    utterance goes on), and it used to be called directly in the same loop
    that drains the audio queue and feeds the VAD's end-of-speech detection.
    Any time transcription took longer than the ~320ms between partial calls,
    that loop fell behind real time — which delays VAD "you've gone quiet"
    detection by exactly that much, silently eating into silence_seconds
    tuning. One in-flight call at a time, dropping the rest, keeps the VAD
    loop running at real-time speed regardless of how slow STT is."""

    def __init__(self, fn, draft=None):
        self._fn = fn
        self._busy = threading.Event()
        # The most recent partial transcript. Kept so semantic turn detection
        # can consult the WORDS at end-of-speech without paying for another
        # transcription — this callback already produced one.
        self.latest_text: str = ""
        # The draft turn this feeds (P1.3.1). `latest_text` was the whole of
        # the state a partial had: no identity, no history, no committed
        # distinction. Everything downstream that wants to react to
        # speech-in-progress had to invent its own bookkeeping around it.
        self.draft = draft

    def note_text(self, text: str) -> None:
        if text:
            self.latest_text = text
            if self.draft is not None:
                self.draft.revise(text)

    def dispatch(self, *args, **kwargs) -> bool:
        """Fire fn(*args, **kwargs) on a background thread. Returns False
        (and drops the call) if a previous dispatch is still running."""
        if self._busy.is_set():
            return False
        self._busy.set()

        def _run():
            try:
                result = self._fn(*args, **kwargs)
                if isinstance(result, str):
                    self.note_text(result)
            except Exception:  # noqa: BLE001 — never let a partial callback crash capture
                pass
            finally:
                self._busy.clear()

        threading.Thread(target=_run, daemon=True).start()
        return True


def nlms_filter(x: np.ndarray, d: np.ndarray, mu: float = 0.3, h_len: int = 128) -> np.ndarray:
    """Normalized Least Mean Squares (NLMS) adaptive filter for echo cancellation."""
    n = len(x)
    if n < h_len or len(d) < h_len:
        return d.copy()
    h = np.zeros(h_len, dtype=np.float32)
    e = np.zeros(n, dtype=np.float32)
    for i in range(h_len, n):
        x_i = x[i - h_len : i][::-1]
        norm = np.dot(x_i, x_i) + 1e-4
        y_i = np.dot(h, x_i)
        e[i] = d[i] - y_i
        h += mu * e[i] * x_i / norm
    return e


class Microphone:
    def __init__(self, cfg):
        self.sr = int(cfg.audio.sample_rate)
        self.silence_rms = float(cfg.audio.silence_rms)
        self.silence_seconds = float(cfg.audio.silence_seconds)
        self.max_seconds = float(cfg.audio.max_seconds)
        self.min_seconds = float(cfg.audio.min_seconds)
        self.block = int(self.sr * 0.03)  # 30 ms frames (energy mode)
        # Kept for the pre-roll (audio.preroll_seconds). Microphone previously
        # read every value it needed in __init__ and dropped cfg.
        self.cfg = cfg
        # Semantic end-of-turn (P1.2.3). VAD says "they went quiet"; this says
        # whether quiet means finished. Disable with
        # audio.turn_detection.enabled: false to fall back to the stopwatch.
        from friday_core.realtime.turn_detector import from_config as _turn_from_config

        turn_cfg = getattr(getattr(cfg, "audio", None), "turn_detection", None)
        self.semantic_turns = bool(getattr(turn_cfg, "enabled", True))
        self.turn_detector = _turn_from_config(cfg)
        # Prosody (P1.2.5). Reads the pitch and energy contour off audio we
        # already have and were throwing away after transcription.
        self.prosody_enabled = bool(getattr(turn_cfg, "prosody", True))
        self._prosody = None
        self._prosody_at = -1

        # The utterance in progress (P1.3.1). One assembler for the process's
        # microphone, because two overlapping drafts is two turns from one
        # utterance.
        self.drafts = DraftAssembler()
        # Called each frame while a draft has text (P1.3.2). The microphone
        # provides the tick because it is the only thing running at frame rate
        # during capture; the POLICY — whether a stable transcript is worth
        # spending GPU on — belongs to the assistant, which is why this is a
        # callback and not a generator the microphone owns.
        self.on_draft_stable = None

        self.vad_mode = str(getattr(cfg.audio, "vad", "silero")).lower()
        self.vad_threshold = float(getattr(cfg.audio, "vad_threshold", 0.5))
        self.idle_timeout = float(getattr(cfg.audio, "idle_timeout", 1.5))
        self._vad = None
        if self.vad_mode == "silero":
            self._init_silero()

    def _init_silero(self):
        try:
            from silero_vad import VADIterator, load_silero_vad

            self._silero_model = load_silero_vad()
            self._vad = VADIterator(
                self._silero_model,
                threshold=self.vad_threshold,
                sampling_rate=16000,
                min_silence_duration_ms=int(self.silence_seconds * 1000),
                speech_pad_ms=120,
            )
            self._silero_chunk = 512  # silero requires 512 samples @ 16k
            print("[mic] smart vad: silero")
        except Exception as e:  # noqa: BLE001
            print(f"[mic] silero unavailable ({e}); using energy vad")
            self.vad_mode = "energy"
            self._vad = None

    # ── public entry ────────────────────────────────────────────────────────
    def record_utterance(self, on_partial=None) -> np.ndarray | None:
        if self._vad is not None:
            return self._record_silero(on_partial=on_partial)
        return self._record_energy(on_partial=on_partial)

    # ── silero neural VAD ────────────────────────────────────────────────────
    def _record_silero(self, on_partial=None) -> np.ndarray | None:
        import torch

        self._vad.reset_states()
        self._prosody, self._prosody_at = None, -1
        draft = self.drafts.open()
        partial_dispatcher = (_PartialDispatcher(on_partial, draft)
                              if on_partial is not None else None)

        # ~256ms inline before P1.2.2 — under the 300-500ms first.talk.md §5
        # calls for, and expressed as a bare maxlen that only meant "256ms"
        # for one particular chunk size.
        preroll = preroll_from_config(self.cfg, self.sr, self._silero_chunk)
        frames: list[np.ndarray] = []
        collecting = False
        # None while they are clearly still speaking; otherwise how long the
        # current pause has lasted, which the turn detector weighs against the
        # words before calling it an ending.
        pending_silence: float | None = None
        total = 0.0
        chunk_dt = self._silero_chunk / self.sr

        # Subscribe to the already-open device (P1.2.1) instead of opening one.
        # `with_history` hands over what the room sounded like BEFORE this call
        # — audio from while she was still speaking, which used to be lost to a
        # closed device and which is exactly when people start talking.
        with shared_capture(self.cfg).subscribe(
                "recorder", with_history=preroll.seconds) as source:
            for chunk in _rechunk(source, self._silero_chunk):
                if chunk is None:
                    # No audio within the read timeout. Advance the clock
                    # anyway: a device that stopped delivering must end the
                    # utterance, not block the voice loop indefinitely.
                    total += SILENT_TICK_SECONDS
                    if not collecting and total >= self.idle_timeout:
                        self.drafts.abandon("no speech")
                        return None
                    if collecting and total >= self.max_seconds:
                        break
                    continue
                total += chunk_dt

                # Echo cancellation (AEC)
                if len(PLAYBACK_BUFFER) >= len(chunk):
                    ref_chunk = np.array([PLAYBACK_BUFFER.popleft() for _ in range(len(chunk))], dtype="float32")
                    try:
                        chunk = nlms_filter(ref_chunk, chunk)
                    except Exception:
                        pass
                else:
                    PLAYBACK_BUFFER.clear()

                try:
                    evt = self._vad(torch.from_numpy(chunk), return_seconds=False)
                except Exception:  # noqa: BLE001
                    evt = None

                if not collecting:
                    preroll.add(chunk)
                    if evt and "start" in evt:
                        collecting = True
                        frames.extend(preroll.drain())
                    elif total >= self.idle_timeout:
                        # Not an utterance. The draft must be dropped, not left
                        # open — a draft that survives into the next utterance
                        # is how she answers something said two turns ago.
                        self.drafts.abandon("no speech")
                        return None  # let the loop re-check state, then come back
                else:
                    frames.append(chunk)
                    if partial_dispatcher is not None and len(frames) % 10 == 0:
                        # fire-and-forget: never let a slow transcribe() delay
                        # the VAD's end-of-speech detection below (see
                        # _PartialDispatcher docstring)
                        partial_dispatcher.dispatch(np.concatenate(frames))

                    if evt and "start" in evt:
                        pending_silence = None      # they carried on talking

                    if evt and "end" in evt:
                        if not self.semantic_turns:
                            break                   # stopwatch behaviour
                        # The VADIterator is configured with
                        # min_silence_duration_ms = silence_seconds, so by the
                        # time this event fires that much quiet has ALREADY
                        # passed. Starting the count at zero would double the
                        # wait — the detector must be told the real elapsed
                        # silence, not the silence since we noticed.
                        pending_silence = self.silence_seconds

                    if pending_silence is not None:
                        # Read the contour of what has been said so far
                        # (P1.2.5). CPU-only, and only once a pause has
                        # started — reading it every frame would cost real
                        # time in the capture loop for a number nobody is
                        # about to use.
                        decision = self.turn_detector.decide(TurnSignals(
                            transcript=draft.text,
                            silence_seconds=pending_silence,
                            speech_seconds=total,
                            vad_active=False,
                            prosody=self._read_prosody(frames),
                        ))
                        if decision.commit:
                            break
                        pending_silence += chunk_dt

                    if total >= self.max_seconds:
                        break

                if self.on_draft_stable is not None and draft.text:
                    try:
                        self.on_draft_stable(draft)
                    except Exception:  # noqa: BLE001
                        # Speculation is an optimisation. It must never be able
                        # to end the user's sentence early or at all.
                        pass

        if not frames:
            self.drafts.abandon("no speech")
            return None
        audio = np.concatenate(frames)
        if len(audio) / self.sr < self.min_seconds:
            self.drafts.abandon("too short to be an utterance")
            return None
        return audio.astype("float32")

    def _read_prosody(self, frames):
        """The shape of the utterance so far, or None.

        Cached per pause: the contour of the last half second does not change
        while nobody is talking, and recomputing it on every 32ms frame of
        silence would burn CPU in the one loop that has to keep up with real
        time.
        """
        if not self.prosody_enabled or not frames:
            return None
        count = len(frames)
        if self._prosody_at == count:
            return self._prosody
        try:
            from friday_core.realtime.prosody import analyse

            self._prosody = analyse(np.concatenate(frames), self.sr)
        except Exception:  # noqa: BLE001 — enrichment never ends a turn
            self._prosody = None
        self._prosody_at = count
        return self._prosody

    # ── energy fallback ──────────────────────────────────────────────────────
    @staticmethod
    def _rms(frame: np.ndarray) -> float:
        return float(np.sqrt(np.mean(np.square(frame)) + 1e-12))

    def _record_energy(self, on_partial=None) -> np.ndarray | None:
        draft = self.drafts.open()
        partial_dispatcher = (_PartialDispatcher(on_partial, draft)
                              if on_partial is not None else None)

        frames: list[np.ndarray] = []
        # This path had NO pre-roll whatsoever, so a machine that fell back to
        # energy VAD (silero failing to load is exactly why this path exists)
        # lost the start of every single utterance, silently.
        preroll = preroll_from_config(self.cfg, self.sr, self.block)
        started = False
        silent_for = 0.0
        total = 0.0
        frame_dt = self.block / self.sr

        with shared_capture(self.cfg).subscribe(
                "recorder", with_history=preroll.seconds) as source:
            for frame in _rechunk(source, self.block):
                if frame is None:
                    total += SILENT_TICK_SECONDS
                    if total > self.max_seconds:
                        if not started:
                            self.drafts.abandon("no speech")
                            return None
                        break        # keep what was captured before it died
                    continue
                rms = self._rms(frame)
                total += frame_dt
                if not started:
                    if rms >= self.silence_rms:
                        started = True
                        frames.extend(preroll.drain())
                        frames.append(frame)
                    else:
                        preroll.add(frame)
                    if total > self.max_seconds:
                        self.drafts.abandon("no speech")
                        return None
                    continue
                frames.append(frame)
                if partial_dispatcher is not None and len(frames) % 10 == 0:
                    # fire-and-forget, same as _record_silero — never let a
                    # slow transcribe() delay the silence_seconds check below
                    partial_dispatcher.dispatch(np.concatenate(frames))

                if self.on_draft_stable is not None and draft.text:
                    try:
                        self.on_draft_stable(draft)
                    except Exception:  # noqa: BLE001
                        # Speculation is an optimisation. It must never be able
                        # to end the user's sentence early or at all.
                        pass
                silent_for = silent_for + frame_dt if rms < self.silence_rms else 0.0
                if silent_for >= self.silence_seconds or total >= self.max_seconds:
                    break

        audio = np.concatenate(frames) if frames else np.array([], dtype="float32")
        if len(audio) / self.sr < self.min_seconds:
            self.drafts.abandon("too short to be an utterance")
            return None
        return audio.astype("float32")


def _playback_deadline(audio: np.ndarray, sample_rate: int) -> float:
    """Bound playback by clip duration plus device-start/flush headroom."""
    import time as _t

    duration = len(audio) / max(float(sample_rate), 1.0)
    return _t.monotonic() + max(5.0, duration + 8.0)


def _output_device_label() -> str:
    """Resolve sounddevice's selected output without blocking playback."""
    sd = _sounddevice()
    try:
        selected = sd.default.device
        try:
            # sounddevice returns an InputOutputPair on real hosts and plain
            # tuples/lists in many test doubles; all support output at index 1.
            index = selected[1]
        except (TypeError, IndexError):
            index = selected
        info = sd.query_devices(index, "output")
        name = info.get("name", "unknown") if hasattr(info, "get") else str(info)
        return f"{index}:{name}"
    except Exception:  # noqa: BLE001 — playback itself remains authoritative
        return "default"


def _audio_shape(audio: np.ndarray) -> tuple[int, int]:
    frames = int(audio.shape[0]) if audio.ndim else int(audio.size)
    channels = int(audio.shape[1]) if audio.ndim > 1 else 1
    return frames, channels


def play(audio: np.ndarray, sample_rate: int) -> PlaybackEvidence:
    """Blocking playback with a bounded wait.

    ``sounddevice.wait()`` can wait forever when the default PipeWire/PulseAudio
    route is stale. Polling the stream gives the caller a classified failure
    instead of making the entire assistant silently hang after synthesis.
    """
    import time as _t

    sd = _sounddevice()
    audio = np.ascontiguousarray(audio, dtype="float32")
    frames, channels = _audio_shape(audio)
    if frames <= 0:
        raise ValueError("cannot play an empty audio buffer")
    deadline = _playback_deadline(audio, sample_rate)
    submitted_at = _t.monotonic()
    output_device = _output_device_label()
    sd.play(audio, sample_rate)
    stream = sd.get_stream()
    if stream is None:
        sd.stop()
        raise RuntimeError("sounddevice did not create an output stream")
    stream_started_at = submitted_at if bool(getattr(stream, "active", False)) else None
    while stream.active:
        if _t.monotonic() >= deadline:
            sd.stop()
            raise TimeoutError("audio playback exceeded clip duration plus 8 seconds")
        _t.sleep(0.04)
    return PlaybackEvidence(
        output_device=output_device,
        sample_rate=int(sample_rate),
        frames=frames,
        channels=channels,
        submitted_at=submitted_at,
        stream_started_at=stream_started_at,
        completed_at=_t.monotonic(),
    )


def play_interruptible(
    audio: np.ndarray, sample_rate: int, should_stop, poll_ms: int = 40
) -> PlaybackEvidence:
    """Gapless playback that can be cut off by barge-in. Uses sd.play (which
    buffers internally → no clicks/gaps) and just polls should_stop(), calling
    sd.stop() to interrupt. Returns structured output-stream evidence."""
    import time as _t

    sd = _sounddevice()
    audio = np.ascontiguousarray(audio, dtype="float32")
    frames, channels = _audio_shape(audio)
    if frames <= 0:
        raise ValueError("cannot play an empty audio buffer")

    # Push played audio to loopback playback buffer for echo cancellation
    try:
        loopback_audio = audio
        if sample_rate != 16000:
            import scipy.signal as signal
            num_samples = int(len(audio) * 16000 / sample_rate)
            loopback_audio = signal.resample(audio, num_samples).astype("float32")
        PLAYBACK_BUFFER.extend(loopback_audio.tolist())
    except Exception:
        pass

    deadline = _playback_deadline(audio, sample_rate)
    submitted_at = _t.monotonic()
    output_device = _output_device_label()
    sd.play(audio, sample_rate)
    stream = sd.get_stream()
    if stream is None:
        sd.stop()
        raise RuntimeError("sounddevice did not create an output stream")
    stream_started_at = submitted_at if bool(getattr(stream, "active", False)) else None
    while stream is not None and stream.active:
        if should_stop():
            sd.stop()
            return PlaybackEvidence(
                output_device=output_device,
                sample_rate=int(sample_rate),
                frames=frames,
                channels=channels,
                submitted_at=submitted_at,
                stream_started_at=stream_started_at,
                completed_at=_t.monotonic(),
                interrupted=True,
            )
        if _t.monotonic() >= deadline:
            sd.stop()
            raise TimeoutError("audio playback exceeded clip duration plus 8 seconds")
        _t.sleep(poll_ms / 1000.0)
    return PlaybackEvidence(
        output_device=output_device,
        sample_rate=int(sample_rate),
        frames=frames,
        channels=channels,
        submitted_at=submitted_at,
        stream_started_at=stream_started_at,
        completed_at=_t.monotonic(),
    )


class ThinkListener:
    """Keeps the mic HOT while FRIDAY is thinking (between hearing you and
    starting to speak). She's silent in that window, so anything captured is
    clean user speech — a follow-up like '...and also check the logs' used to
    fall into dead air and be lost. Captured audio is handed back to the caller
    and queued as the next command.

    Energy-endpointed on purpose: it must not share the silero VAD instance the
    main Microphone uses (stateful, not concurrency-safe), and the think window
    is quiet, so a simple threshold is reliable there."""

    def __init__(self, sample_rate: int = 16000, silence_rms: float = 0.010,
                 silence_seconds: float = 1.0, max_seconds: float = 15.0,
                 min_seconds: float = 0.5):
        import threading

        self.sr = sample_rate
        self.silence_rms = silence_rms
        self.silence_seconds = silence_seconds
        self.max_seconds = max_seconds
        self.min_seconds = min_seconds
        self.captured: np.ndarray | None = None
        self._stop = False
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def _run(self):
        block = int(self.sr * 0.03)
        dt = block / self.sr
        frames: list[np.ndarray] = []
        started = False
        silent = 0.0
        total = 0.0
        try:
            with shared_capture().subscribe("think-listener") as source:
                for mono in _rechunk(source, block):
                    if self._stop or total >= self.max_seconds:
                        break
                    if mono is None:
                        total += SILENT_TICK_SECONDS
                        continue
                    total += dt
                    rms = float(np.sqrt(np.mean(np.square(mono)) + 1e-12))
                    if not started:
                        if rms >= self.silence_rms:
                            started = True
                            frames.append(mono)
                        continue
                    frames.append(mono)
                    silent = silent + dt if rms < self.silence_rms else 0.0
                    if silent >= self.silence_seconds:
                        break
            if frames and (len(frames) * dt) >= self.min_seconds:
                self.captured = np.concatenate(frames).astype("float32")
        except Exception:  # noqa: BLE001
            pass
        finally:
            self._done.set()

    def stop_and_get(self, timeout: float = 1.5) -> np.ndarray | None:
        """Stop listening and return whatever full utterance was captured. Short
        timeout — the caller is about to speak and must not be delayed."""
        self._stop = True
        self._done.wait(timeout)
        return self.captured


class BargeMonitor:
    """Watches the mic while FRIDAY is speaking. Flags a barge-in when the user's
    voice rises clearly above the speaker echo (works great with headphones; with
    speakers it triggers when you talk over her). Energy-gated to avoid her own
    voice tripping it.

    With `capture=True` it doesn't just DETECT the interruption — it RECORDS it
    (with a short preroll so the first word isn't lost) until the user goes quiet.
    The caller gets the audio via wait_capture() and can run it as the next
    command, so cutting her off flows straight into the next turn instead of
    being thrown away and repeated. That's the difference between walkie-talkie
    and conversation."""

    def __init__(self, sample_rate: int = 16000, factor: float = 2.3, min_speech: float = 0.28,
                 capture: bool = True, silence_seconds: float = 1.0, max_capture: float = 12.0):
        import threading

        self.sr = sample_rate
        self.factor = factor
        self.min_speech = min_speech
        self.capture = capture
        self.silence_seconds = silence_seconds
        self.max_capture = max_capture
        self._stop = False
        self._barged = False
        self.captured: np.ndarray | None = None
        self._done = threading.Event()
        #: Set the instant the interruption is confirmed. The caller used to
        #: POLL `barged` every 40ms, which put up to 40ms of avoidable delay
        #: between the user speaking and the audio stopping — a quarter of the
        #: 250ms budget spent on a sleep loop.
        self.barged_event = threading.Event()
        #: Fired on the same instant, on the monitor's thread. This is how the
        #: rest of the cancellation chain (§9) starts without anyone polling:
        #: stop playback, cancel pending TTS, cancel the generation.
        self.on_barge = None
        self.barged_at: float | None = None

    def start(self):
        import threading

        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        block = int(self.sr * 0.03)
        dt = block / self.sr
        # Two-phase baseline: a short MEDIAN-of-several-frames seed (robust
        # against any one frame being unusually quiet or loud — a single-
        # frame seed regressed straight into the same failure class this was
        # built to fix: one quiet 30ms sample as the entire reference point
        # made ordinary room noise look "loud" relative to it and false-
        # triggered on nearly every attempt to speak, synthesized=0 every
        # time), THEN continuous EMA adaptation for the rest of the window —
        # a frozen baseline from only the seed window underestimates her own
        # echo once her reply's natural volume rises later in the sentence
        # (the original bug this class had: "opening youtube for you" got
        # picked up by the mic, exceeded a stale baseline, and was recorded
        # as a genuine barge-in). Only updated on QUIET frames, so an actual
        # barge-in can't drag the baseline up to swallow itself.
        seed_frames = max(1, int(0.3 / dt))
        seed: list[float] = []
        baseline: float | None = None
        alpha = 0.05
        loud = 0.0
        preroll: deque[np.ndarray] = deque(maxlen=max(1, int(0.6 / dt)))  # ~0.6s before the barge
        try:
            # Shares the one open device with the recorder (P1.2.1). These two
            # used to open the microphone separately, and the handover between
            # them was a close followed by an open — a window in which a real
            # interruption landed on no open stream at all.
            with shared_capture().subscribe("barge-monitor") as source:
                frames = _rechunk(source, block)
                for mono in frames:
                    if self._stop:
                        break
                    if mono is None:
                        continue
                    rms = float(np.sqrt(np.mean(np.square(mono)) + 1e-9))
                    if baseline is None:               # seeding phase
                        seed.append(rms)
                        if len(seed) < seed_frames:
                            continue
                        baseline = float(np.median(seed)) + 1e-6
                        continue
                    preroll.append(mono)
                    if rms > baseline * self.factor:
                        loud += dt
                        if loud >= self.min_speech:
                            self._confirm_barge()
                            if self.capture:
                                self._record_interruption(frames, list(preroll), baseline, dt)
                            return
                    else:
                        loud = 0.0
                        baseline = baseline * (1 - alpha) + rms * alpha
        except Exception:  # noqa: BLE001
            pass
        finally:
            self._done.set()

    def _confirm_barge(self) -> None:
        """The interruption is real. Start the cancellation chain immediately.

        Everything downstream of this — playback, pending TTS, the generation —
        is cancelled off this one instant, so the 250ms budget is spent on the
        cancellations themselves rather than on noticing.
        """
        self._barged = True
        self.barged_at = time.time()
        self.barged_event.set()
        callback = self.on_barge
        if callback is not None:
            try:
                callback()
            except Exception:  # noqa: BLE001
                # A failure here must not stop the capture that follows, which
                # is what turns the interruption into the next command.
                pass

    def _record_interruption(self, source, frames: list, baseline: float, dt: float):
        """Keep recording after the barge until the user goes quiet. Her own audio
        is cut the moment `barged` flips, so the tail is clean speech, and quiet =
        below the echo-era baseline (generous — the room is quieter now)."""
        silent = 0.0
        total = len(frames) * dt
        for mono in source:
            if self._stop or total >= self.max_capture:
                break
            if mono is None:
                total += SILENT_TICK_SECONDS
                continue
            frames.append(mono)
            total += dt
            rms = float(np.sqrt(np.mean(np.square(mono)) + 1e-9))
            if rms < baseline:
                silent += dt
                if silent >= self.silence_seconds:
                    break
            else:
                silent = 0.0
        if frames:
            self.captured = np.concatenate(frames).astype("float32")

    def reset_barge(self) -> None:
        """Un-flag a barge that turned out to be a backchannel (P1.4.3).

        The monitor's own thread has already returned by this point — it stops
        watching once it fires — so a resumed reply needs a NEW monitor to stay
        interruptible. This only clears the flags the caller reads.
        """
        self._barged = False
        self.barged_at = None
        self.barged_event.clear()
        self.captured = None

    def wait_capture(self, timeout: float = 15.0) -> np.ndarray | None:
        """Block until the interruption capture finishes (or timeout); returns the
        recorded audio, or None if there was no barge / nothing usable."""
        if not self._barged:
            return None
        self._done.wait(timeout)
        return self.captured

    def stop(self):
        self._stop = True

    @property
    def barged(self) -> bool:
        return self._barged

    def should_stop(self) -> bool:
        return self._barged
