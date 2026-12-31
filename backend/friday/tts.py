"""Text-to-speech. Pluggable engines, all expose say(text, emotion=None).

Default: edge (Microsoft Edge neural voices — natural + expressive, free, online).
Optional: pyttsx3 (offline Windows SAPI, robotic), kokoro (local neural, needs HF).

Emotion colours the delivery (rate/pitch) so FRIDAY doesn't sound flat — the
brain can prefix a reply with [happy]/[excited]/[calm]/[serious]/[sad]/[curious]
and the assistant passes it here.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field


def _speakable(text: str | None) -> bool:
    """Is there anything to say here? A separator like "---" gives no audio, and
    counting it as a phrase made the whole reply look failed and be said twice."""
    return any(ch.isalnum() for ch in text or "")


def _finished_speaking(speaker, patience: float = 30.0) -> bool:
    """Wait for a streaming voice to finish; False if it hangs.

    The limit is on SILENCE, not on length. A flat 30 seconds declared every
    longer answer broken while it was still talking, and then said it all again.
    """
    seen, since = None, time.monotonic()
    while speaker._synth_t.is_alive() or speaker._play_t.is_alive():
        now = (speaker._synthesized_chunks, speaker._played_chunks)
        if now != seen:
            seen, since = now, time.monotonic()
        elif time.monotonic() - since > patience:
            return False
        speaker._synth_t.join(timeout=0.05)
        speaker._play_t.join(timeout=0.05)
    return True


class TTSDeliveryError(RuntimeError):
    """A non-empty response could not be delivered as audible speech."""


class TTSSynthesisError(TTSDeliveryError):
    """The selected provider did not produce a valid audio buffer."""


class TTSPlaybackError(TTSDeliveryError):
    """Audio existed, but the configured output route did not play it."""


@dataclass(frozen=True)
class TTSDelivery:
    engine: str
    synthesized_chunks: int
    played_chunks: int
    interrupted: bool = False
    playback_evidence: tuple[object, ...] = field(default_factory=tuple)

    @property
    def delivered(self) -> bool:
        return self.played_chunks > 0

    def evidence_summary(self) -> str:
        summaries = []
        for item in self.playback_evidence:
            describe = getattr(item, "log_summary", None)
            summaries.append(describe() if callable(describe) else str(item))
        return " | ".join(summaries)


def _playback_result(result) -> tuple[bool, tuple[object, ...]]:
    """Normalize new evidence objects and legacy/test boolean playback results."""
    if hasattr(result, "interrupted"):
        return bool(result.interrupted), (result,)
    return bool(result), ()

# emotion -> (rate%, pitchHz) OFFSETS added on top of the baseline pace/pitch.
# kept low-medium per voice.md (40% expressiveness): FRIDAY reads as confident and
# composed, never cartoonish. pace carries most of the "energy"; pitch barely moves.
EMOTION_EDGE = {
    "neutral":  (0, 0),
    "happy":    (5, 3),
    "excited":  (9, 6),
    "calm":     (-6, -2),
    "serious":  (-3, -1),
    "sad":      (-8, -4),
    "curious":  (4, 2),
    "thinking": (-2, 0),
}

# default native voice per detected language (boss talks en / hi / gu)
DEFAULT_VOICES = {
    "en": "en-US-AriaNeural",
    "hi": "hi-IN-SwaraNeural",
    "gu": "gu-IN-DhwaniNeural",
}


def _trim_silence(data, sr, thresh: float = 0.006, pad_ms: int = 30):
    """Trim leading/trailing dead air so FRIDAY starts speaking immediately and
    doesn't leave a gap at the end (a big part of the 'snappy, real-time' feel)."""
    import numpy as np

    mono = data.mean(axis=1) if getattr(data, "ndim", 1) > 1 else data
    loud = np.where(np.abs(mono) > thresh)[0]
    if len(loud) == 0:
        return data
    pad = int(sr * pad_ms / 1000)
    a = max(0, loud[0] - pad)
    b = min(len(mono), loud[-1] + pad)
    return data[a:b]


def detect_lang(text: str) -> str:
    """Pick language by unicode script so the right native voice is used.
    gujarati U+0A80–0AFF, devanagari (hindi) U+0900–097F, else english."""
    gu = sum(0x0A80 <= ord(c) <= 0x0AFF for c in text)
    hi = sum(0x0900 <= ord(c) <= 0x097F for c in text)
    if gu and gu >= hi:
        return "gu"
    if hi:
        return "hi"
    return "en"


def _build_tts_engine(cfg, engine: str):
    engine = engine.lower()
    if engine == "edge":
        return EdgeTTS(cfg)
    if engine == "piper":
        return PiperTTS(cfg)
    if engine == "pyttsx3":
        return Pyttsx3TTS(cfg)
    if engine == "kokoro":
        return KokoroTTS(cfg)
    raise ValueError(f"unknown tts engine: {engine}")


class ResilientTTS:
    """Lazy local fallback without hiding shared output-device failures."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.primary_name = str(cfg.tts.engine).lower()
        self.primary = _build_tts_engine(cfg, self.primary_name)
        configured = getattr(cfg.tts, "fallback_engines", ("pyttsx3",))
        self.fallback_names = [
            str(name).lower()
            for name in configured
            if str(name).lower() != self.primary_name
        ]
        self._fallbacks: dict[str, object] = {}
        self._active = self.primary
        self.supports_streaming = callable(getattr(self.primary, "say_stream", None))

    def _provider(self, name: str):
        if name not in self._fallbacks:
            self._fallbacks[name] = _build_tts_engine(self.cfg, name)
        return self._fallbacks[name]

    def say(self, text: str, emotion: str | None = None, should_stop=None) -> TTSDelivery:
        errors: list[str] = []
        for name in (self.primary_name, *self.fallback_names):
            try:
                provider = self.primary if name == self.primary_name else self._provider(name)
                report = provider.say(text, emotion=emotion, should_stop=should_stop)
                self._active = provider
                if isinstance(report, TTSDelivery):
                    if report.delivered or report.interrupted or not text.strip():
                        return report
                    raise TTSSynthesisError(f"{name} returned no delivery evidence")
                # Compatibility for optional providers not yet returning a report.
                return TTSDelivery(name, 1, 1)
            except TTSPlaybackError:
                # Providers share the same sounddevice route. A different voice
                # engine cannot repair a disconnected or stale speaker sink.
                raise
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{name}: {type(exc).__name__}: {exc}")
        raise TTSDeliveryError("all local TTS providers failed — " + " | ".join(errors))

    def say_stream(self):
        # Streaming begins on the fastest local provider. The assistant retries
        # the complete final text through say() if verified stream close fails.
        if not self.supports_streaming:
            raise TTSDeliveryError(f"{self.primary_name} does not support streaming")
        self._active = self.primary
        return self.primary.say_stream()

    def stop(self):
        return self._active.stop()


def build_tts(cfg):
    return ResilientTTS(cfg)


class EdgeTTS:
    """Microsoft Edge neural TTS. Natural, expressive, many voices. Needs internet."""

    def __init__(self, cfg):
        import sounddevice  # noqa: F401 — fail early if audio stack missing

        # per-language voices; falls back to defaults. boss speaks en / hi / gu.
        self.voices = dict(DEFAULT_VOICES)
        vc = getattr(cfg.tts, "voices", None)
        if vc is not None:
            for k in ("en", "hi", "gu"):
                v = getattr(vc, k, None)
                if v:
                    self.voices[k] = v
        # legacy single-voice override for english
        legacy = getattr(cfg.tts, "edge_voice", None)
        if legacy and legacy not in (None, "null"):
            self.voices["en"] = legacy

        # delivery: baseline pace (~1.1x snappy, per voice.md) + gentle pitch + volume
        self.base_pct = int(getattr(cfg.tts, "rate_pct", 6))      # +6% ≈ 1.1x
        self.base_pitch = int(getattr(cfg.tts, "pitch_hz", 0))
        self.volume = str(getattr(cfg.tts, "volume", "+0%"))

        # mastering chain (EQ/compression/room) — what makes her sound *present*
        self.fx_on = bool(getattr(cfg.tts, "master", True))
        self.fx_params = {k: getattr(cfg.tts, k, None)
                          for k in ("warmth", "air", "room")}
        # high-level "presence" dial -> compressor make-up gain
        pres = getattr(cfg.tts, "presence", None)
        if pres is not None:
            self.fx_params["comp_makeup"] = pres
        self.fx_params = {k: v for k, v in self.fx_params.items() if v is not None}

        self._stop = False
        self.last_error: Exception | None = None
        print(f"[tts] edge neural — en={self.voices['en']} hi={self.voices['hi']} "
              f"gu={self.voices['gu']} | pace {self.base_pct:+d}% master={'on' if self.fx_on else 'off'}")

    def _params(self, emotion: str | None):
        r_off, p_off = EMOTION_EDGE.get((emotion or "neutral").lower(), (0, 0))
        return f"{self.base_pct + r_off:+d}%", f"{self.base_pitch + p_off:+d}Hz"

    def _synth_one(self, text: str, voice: str, rate: str, pitch: str, volume: str = "+0%"):
        """Synthesize one chunk -> (samples, sr) or None. Retries a bad mp3 once."""
        import asyncio
        import os
        import tempfile
        import uuid

        import edge_tts
        import soundfile as sf

        path = os.path.join(tempfile.gettempdir(), f"friday_tts_{uuid.uuid4().hex}.mp3")

        async def synth():
            await edge_tts.Communicate(text, voice, rate=rate, pitch=pitch, volume=volume).save(path)

        try:
            for attempt in range(2):
                try:
                    asyncio.run(synth())
                    data, sr = sf.read(path, dtype="float32")
                    if len(data) < 32:
                        raise ValueError("empty audio")
                    data = _trim_silence(data, sr)
                    if self.fx_on:                       # broadcast-grade mastering
                        from .voicefx import master
                        data = master(data, sr, self.fx_params)
                    self.last_error = None
                    return data, sr
                except Exception as exc:  # noqa: BLE001
                    self.last_error = exc
                    if attempt == 1:
                        return None
        finally:
            try:
                os.remove(path)
            except Exception:  # noqa: BLE001
                pass
        return None

    def say(self, text: str, emotion: str | None = None, should_stop=None) -> TTSDelivery:
        import queue
        import re
        import threading

        from .audio import play, play_interruptible

        if not text.strip():
            return TTSDelivery("edge", 0, 0)
        rate, pitch = self._params(emotion)
        volume = self.volume
        voice = self.voices[detect_lang(text)]

        # split into sentences and PIPELINE: synthesize the next sentence while the
        # current one is playing, so she starts talking in ~1s instead of waiting
        # for the whole paragraph to synthesize over the network (the 6-7s lag).
        sentences = [s.strip() for s in re.split(r"(?<=[.!?…।])\s+", text.strip()) if s.strip()]
        if not sentences:
            return TTSDelivery("edge", 0, 0)
        audio_q: "queue.Queue" = queue.Queue(maxsize=4)
        stats = {"synthesized": 0, "played": 0, "interrupted": False}
        evidence: list[object] = []

        def producer():
            for s in sentences:
                if should_stop is not None and should_stop():
                    break
                res = self._synth_one(s, voice, rate, pitch, volume)
                if res is not None:
                    stats["synthesized"] += 1
                    audio_q.put(res)
            audio_q.put(None)

        threading.Thread(target=producer, daemon=True).start()
        self._stop = False
        try:
            while True:
                item = audio_q.get()
                if item is None:
                    break
                if should_stop is not None and should_stop():
                    stats["interrupted"] = True
                    break
                data, sr = item
                if should_stop is not None:
                    interrupted, observed = _playback_result(
                        play_interruptible(data, sr, should_stop)
                    )
                    evidence.extend(observed)
                    if interrupted:
                        stats["interrupted"] = True
                        break
                    stats["played"] += 1
                else:
                    _interrupted, observed = _playback_result(play(data, sr))
                    evidence.extend(observed)
                    stats["played"] += 1
        except Exception as exc:
            raise TTSPlaybackError(f"Edge audio playback failed: {exc}") from exc

        report = TTSDelivery(
            "edge", stats["synthesized"], stats["played"], stats["interrupted"],
            tuple(evidence),
        )
        if not report.delivered and not report.interrupted:
            detail = f": {self.last_error}" if self.last_error is not None else ""
            raise TTSSynthesisError(f"Edge returned no playable audio{detail}") from self.last_error
        return report

    def say_stream(self):
        """Return a live speaker you feed sentences to AS they're generated, so
        FRIDAY starts talking while the brain is still writing (overlaps thinking +
        speaking). Two threads: one synthesizes ahead, one plays in order."""
        return _EdgeStream(self)

    def stop(self):
        import sounddevice as sd

        sd.stop()


class _EdgeStream:
    def __init__(self, tts: "EdgeTTS"):
        import queue
        import threading

        self.tts = tts
        self.emotion = None
        self._interrupted = False     # set by interrupt() on barge-in
        self._in = queue.Queue()
        self._audio = queue.Queue(maxsize=8)
        self._synth_t = threading.Thread(target=self._synth_worker, daemon=True)
        self._play_t = threading.Thread(target=self._play_worker, daemon=True)
        self._fed_chunks = 0
        self._synthesized_chunks = 0
        self._played_chunks = 0
        self._synth_error: Exception | None = None
        self._play_error: Exception | None = None
        self._playback_evidence: list[object] = []
        self._synth_t.start()
        self._play_t.start()

    def feed(self, sentence: str):
        if _speakable(sentence) and not self._interrupted:
            self._fed_chunks += 1
            self._in.put(sentence.strip())

    def interrupt(self):
        """Barge-in: stop talking RIGHT NOW (cut current audio + drop the rest)."""
        self._interrupted = True
        try:
            import sounddevice as sd
            sd.stop()
        except Exception:  # noqa: BLE001
            pass
        try:
            self._in.put_nowait(None)   # unblock the synth worker
        except Exception:  # noqa: BLE001
            pass

    def close(self) -> TTSDelivery:
        self._in.put(None)
        if not _finished_speaking(self):
            raise TTSPlaybackError("Edge streaming workers made no progress for 30 seconds")
        report = TTSDelivery(
            "edge", self._synthesized_chunks, self._played_chunks, self._interrupted,
            tuple(self._playback_evidence),
        )
        if self._fed_chunks == 0:
            return report          # nothing to say is not a TTS failure — see _KokoroStream.close
        if not report.interrupted:
            if self._play_error is not None:
                raise TTSPlaybackError(f"Edge stream playback failed: {self._play_error}") from self._play_error
            if self._synth_error is not None or report.synthesized_chunks < self._fed_chunks:
                detail = f": {self._synth_error}" if self._synth_error is not None else ""
                raise TTSSynthesisError(f"Edge stream did not synthesize every phrase{detail}") from self._synth_error
            if not report.delivered:
                raise TTSSynthesisError("Edge stream produced no playable audio")
        return report

    def _synth_worker(self):
        vol = self.tts.volume
        while not self._interrupted:
            s = self._in.get()
            if s is None:
                break
            rate, pitch = self.tts._params(self.emotion)  # emotion set after first feed
            res = self.tts._synth_one(s, self.tts.voices[detect_lang(s)], rate, pitch, vol)
            if res is not None and not self._interrupted:
                self._synthesized_chunks += 1
                self._audio.put(res)
            elif res is None and self.tts.last_error is not None:
                self._synth_error = self.tts.last_error
        self._audio.put(None)

    def _play_worker(self):
        from .audio import play_interruptible

        while True:
            item = self._audio.get()
            if item is None:
                break
            if self._interrupted:
                continue   # drain the rest without playing
            try:
                interrupted, observed = _playback_result(
                    play_interruptible(
                        item[0], item[1], should_stop=lambda: self._interrupted
                    )
                )
                self._playback_evidence.extend(observed)
                if not interrupted:
                    self._played_chunks += 1
            except Exception as exc:  # noqa: BLE001
                self._play_error = exc


class Pyttsx3TTS:
    def __init__(self, cfg):
        import pyttsx3

        self.engine = pyttsx3.init()
        self.base_rate = int(cfg.tts.rate)
        self.engine.setProperty("rate", self.base_rate)
        want = cfg.tts.voice
        if want not in (None, "null"):
            for v in self.engine.getProperty("voices"):
                if str(want).lower() in (v.id + " " + v.name).lower():
                    self.engine.setProperty("voice", v.id)
                    break
        print("[tts] pyttsx3 ready")

    def say(self, text: str, emotion: str | None = None, should_stop=None) -> TTSDelivery:
        text = (text or "").strip()
        if not text:
            return TTSDelivery("pyttsx3", 0, 0)
        # crude emotion: faster/slower speech (pyttsx3 can't be interrupted mid-word)
        delta = {"excited": 28, "happy": 16, "curious": 10, "calm": -16, "sad": -24, "serious": -8}
        try:
            self.engine.setProperty("rate", self.base_rate + delta.get((emotion or "").lower(), 0))
            self.engine.say(text)
            self.engine.runAndWait()
        except Exception as exc:
            raise TTSPlaybackError(f"pyttsx3 playback failed: {exc}") from exc
        return TTSDelivery("pyttsx3", 1, 1)

    def stop(self):
        try:
            self.engine.stop()
        except Exception:  # noqa: BLE001
            pass


def _download(url: str, path) -> None:
    """Save url as path, or leave nothing there. A half-finished file under the
    real name would count as downloaded and break her voice on every later start."""
    import requests

    part = path.with_name(path.name + ".part")
    try:
        with requests.get(url, stream=True, timeout=30) as r:
            r.raise_for_status()
            want = int(r.headers.get("content-length") or 0)
            done, shown = 0, 0
            with open(part, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
                    done += len(chunk)
                    if want and done * 10 // want > shown:
                        shown = done * 10 // want
                        print(f"[tts]   {path.name}: {shown * 10}% of {want // 1_000_000} MB")
        if want and done != want:
            raise OSError(f"{path.name}: got {done} of {want} bytes")
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


class KokoroTTS:
    def __init__(self, cfg):
        import os
        from pathlib import Path

        # kokoro_onnx's phonemizer backend falls back to espeak-ng's own
        # compiled-in default data path (a CI build path from wherever the
        # espeakng-loader wheel was built, e.g. /home/runner/work/...) unless
        # these are set explicitly before espeak initializes. On this
        # machine that showed up as an intermittent "No such file or
        # directory: .../phontab" failure — set them unconditionally so
        # nothing can fall through to the baked-in default.
        import espeakng_loader
        os.environ["PHONEMIZER_ESPEAK_LIBRARY"] = espeakng_loader.get_library_path()
        os.environ["PHONEMIZER_ESPEAK_DATA_PATH"] = espeakng_loader.get_data_path()

        from kokoro_onnx import Kokoro

        root = Path(cfg._root) if hasattr(cfg, "_root") else Path(__file__).parent.parent
        model_path = root / "voices" / "kokoro-v1.0.onnx"
        voices_path = root / "voices" / "voices-v1.0.bin"

        if not model_path.exists() or not voices_path.exists():
            model_path.parent.mkdir(parents=True, exist_ok=True)
            print("[tts] Downloading Kokoro ONNX model and voices...")
            
            model_url = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
            voices_url = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"
            
            for url, path in [(model_url, model_path), (voices_url, voices_path)]:
                if not path.exists():
                    print(f"[tts] Downloading {url} -> {path}...")
                    _download(url, path)
            print("[tts] Download complete.")

        self.kokoro = Kokoro(str(model_path), str(voices_path))
        self.voice = getattr(cfg.tts, "kokoro_voice", "af_heart") or "af_heart"
        self.speed = float(getattr(cfg.tts, "kokoro_speed", 1.0) or 1.0)
        self.sr = 24000
        self.last_error: Exception | None = None
        
        self.fx_on = bool(getattr(cfg.tts, "master", True))
        self.fx_params = {k: getattr(cfg.tts, k, None)
                          for k in ("warmth", "air", "room")}
        pres = getattr(cfg.tts, "presence", None)
        if pres is not None:
            self.fx_params["comp_makeup"] = pres
        self.fx_params = {k: v for k, v in self.fx_params.items() if v is not None}
        
        print(f"[tts] kokoro ONNX ready (voice={self.voice})")

    def say(self, text: str, emotion: str | None = None, should_stop=None) -> TTSDelivery:
        from .audio import play, play_interruptible

        text = (text or "").strip()
        if not text or not re.search(r"[a-zA-Z0-9]", text):
            return TTSDelivery("kokoro", 0, 0)
        speed = self.speed * (1.12 if emotion in ("excited", "happy") else 0.92 if emotion in ("calm", "sad") else 1.0)
        try:
            samples, sample_rate = self.kokoro.create(
                text,
                voice=self.voice,
                speed=speed,
                lang="en-us"
            )
        except Exception as exc:
            self.last_error = exc
            raise TTSSynthesisError(f"Kokoro synthesis failed: {exc}") from exc

        if samples is None or len(samples) == 0:
            self.last_error = TTSSynthesisError("Kokoro returned an empty audio buffer")
            raise self.last_error

        try:
            samples = _trim_silence(samples, sample_rate)
            if self.fx_on:
                from .voicefx import master
                samples = master(samples, sample_rate, self.fx_params)
            interrupted = False
            evidence: tuple[object, ...] = ()
            if should_stop is not None:
                interrupted, evidence = _playback_result(
                    play_interruptible(samples, sample_rate, should_stop)
                )
            else:
                _ignored, evidence = _playback_result(play(samples, sample_rate))
        except Exception as exc:
            self.last_error = exc
            raise TTSPlaybackError(f"Kokoro audio playback failed: {exc}") from exc

        self.last_error = None
        return TTSDelivery(
            "kokoro", 1, 0 if interrupted else 1, interrupted, evidence
        )

    def _synth_one(self, text: str, speed: float):
        """Synthesize a single phrase -> (samples, sr) or None."""
        text = (text or "").strip()
        if not text or not re.search(r"[a-zA-Z0-9]", text):
            return None
        try:
            samples, sr = self.kokoro.create(text, voice=self.voice, speed=speed, lang="en-us")
            if samples is not None and len(samples) > 0:
                samples = _trim_silence(samples, sr)
                if self.fx_on:
                    from .voicefx import master
                    samples = master(samples, sr, self.fx_params)
                return samples, sr
        except Exception as e:  # noqa: BLE001
            self.last_error = e
            print(f"[tts] kokoro synth failed ({e})")
        return None

    def say_stream(self):
        """Return a live speaker that accepts sentences as they arrive from the LLM,
        synthesizing ahead so FRIDAY starts talking within ~0.5s of first phrase.
        Matches the _EdgeStream / _PiperStream pipeline architecture."""
        return _KokoroStream(self)

    def stop(self):
        import sounddevice as sd

        sd.stop()


class _KokoroStream:
    """Pipelined Kokoro streaming speaker.

    Two worker threads:
    - synth_worker: pulls sentences from _in queue, runs Kokoro, puts PCM into _audio queue.
    - play_worker: pulls PCM from _audio queue, plays in order, stops instantly on interrupt().

    This means phrase N+1 is already synthesized by the time phrase N finishes playing,
    so there are no gaps between sentences (the main Kokoro UX problem without streaming).
    """

    def __init__(self, tts: "KokoroTTS"):
        import queue
        import threading

        self.tts = tts
        self.emotion: str | None = None
        self._interrupted = False
        self._in: "queue.Queue[str | None]" = queue.Queue()
        self._audio: "queue.Queue[tuple | None]" = queue.Queue(maxsize=8)
        self._synth_t = threading.Thread(target=self._synth_worker, daemon=True)
        self._play_t = threading.Thread(target=self._play_worker, daemon=True)
        self._synthesized_chunks = 0
        self._played_chunks = 0
        self._fed_chunks = 0
        self._opener_chunks = 0     # pre-rendered openers; never counted as the reply
        self._synth_error: Exception | None = None
        self._play_error: Exception | None = None
        self._playback_evidence: list[object] = []
        self._synth_t.start()
        self._play_t.start()

    def feed(self, sentence: str):
        """Feed the next sentence fragment from the LLM stream."""
        if _speakable(sentence) and not self._interrupted:
            self._fed_chunks += 1
            self._in.put(sentence.strip())

    def feed_pcm(self, samples, sample_rate: int):
        """Queue ALREADY-SYNTHESIZED audio ahead of the generated reply.

        Used by the opener cache (friday/openers.py) to start speaking while
        the model is still producing its first phrase — a queue put costs
        microseconds where synthesis costs 0.4-0.6s. Playback is ordered, so
        the opener plays first and the real reply follows behind it.

        Deliberately NOT counted in _fed_chunks / _synthesized_chunks: those
        drive close()'s "was this a real delivery?" checks, and an opener is
        not the reply. Counting it would make a turn that produced no actual
        speech look delivered, suppressing the batch-retry that speaks the
        empty-reply fallback (see assistant._stream_speak).
        """
        if samples is None or self._interrupted:
            return
        self._opener_chunks += 1
        self._audio.put((samples, sample_rate))

    def interrupt(self):
        """Barge-in: stop talking immediately, drop all queued audio."""
        self._interrupted = True
        try:
            import sounddevice as sd
            sd.stop()
        except Exception:  # noqa: BLE001
            pass
        try:
            self._in.put_nowait(None)   # unblock synth_worker
        except Exception:  # noqa: BLE001
            pass

    def close(self) -> TTSDelivery:
        """Signal done, wait for workers, and prove that audio was delivered."""
        self._in.put(None)
        if not _finished_speaking(self):
            raise TTSPlaybackError("Kokoro streaming workers made no progress for 30 seconds")
        report = TTSDelivery(
            "kokoro",
            self._synthesized_chunks,
            self._played_chunks,
            self._interrupted,
            tuple(self._playback_evidence),
        )
        # Nothing was ever fed => the model produced no speakable text. That is
        # NOT a TTS failure, and reporting it as one actively misdiagnosed a
        # real incident: when a reasoning model burned its whole token budget
        # before emitting any content, every turn logged
        #   [tts-error] voice delivery failed during stream:
        #   TTSSynthesisError: Kokoro stream produced no playable audio
        # which pointed at Kokoro (and cost real debugging time) when the TTS
        # engine was working perfectly and simply had nothing to speak. The
        # caller already handles an empty reply with its own fallback.
        if self._fed_chunks == 0:
            return report
        if not report.interrupted:
            if self._play_error is not None:
                raise TTSPlaybackError(f"Kokoro stream playback failed: {self._play_error}") from self._play_error
            if self._synth_error is not None or report.synthesized_chunks < self._fed_chunks:
                detail = f": {self._synth_error}" if self._synth_error is not None else ""
                raise TTSSynthesisError(f"Kokoro stream did not synthesize every phrase{detail}") from self._synth_error
        if not report.delivered and not report.interrupted:
            detail = f": {self._synth_error}" if self._synth_error is not None else ""
            raise TTSSynthesisError(f"Kokoro stream produced no playable audio{detail}") from self._synth_error
        return report

    def _synth_worker(self):
        while not self._interrupted:
            s = self._in.get()
            if s is None:
                break
            speed = self.tts.speed * (
                1.12 if self.emotion in ("excited", "happy")
                else 0.92 if self.emotion in ("calm", "sad")
                else 1.0
            )
            res = self.tts._synth_one(s, speed)
            if res is not None and not self._interrupted:
                self._synthesized_chunks += 1
                self._audio.put(res)
            elif res is None and self.tts.last_error is not None:
                self._synth_error = self.tts.last_error
        self._audio.put(None)  # signal play_worker to finish

    def _play_worker(self):
        from .audio import play_interruptible

        while True:
            item = self._audio.get()
            if item is None:
                break
            if self._interrupted:
                continue    # drain without playing
            try:
                interrupted, observed = _playback_result(
                    play_interruptible(
                        item[0], item[1], should_stop=lambda: self._interrupted
                    )
                )
                self._playback_evidence.extend(observed)
                if not interrupted:
                    self._played_chunks += 1
            except Exception as exc:  # noqa: BLE001
                self._play_error = exc




class PiperTTS:
    """LOCAL neural TTS (Piper). Runs fully on-device via onnxruntime — no network,
    so there's zero per-sentence latency: she talks instantly and gaplessly. Set
    tts.engine: piper and tts.piper_model to a downloaded .onnx voice."""

    def __init__(self, cfg):
        from pathlib import Path

        import sounddevice  # noqa: F401 — fail early if audio stack missing
        from piper import PiperVoice

        t = cfg.tts
        root = cfg._root  # type: ignore[attr-defined]
        model = getattr(t, "piper_model", None)
        if not model:
            raise ValueError("tts.piper_model not set (path to a piper .onnx voice)")
        mp = Path(model)
        mp = mp if mp.is_absolute() else (root / mp).resolve()
        self.use_cuda = bool(getattr(t, "piper_cuda", False))
        try:
            self.voice = PiperVoice.load(str(mp), use_cuda=self.use_cuda)
        except TypeError:
            self.voice = PiperVoice.load(str(mp))   # older signature

        rate_pct = int(getattr(t, "rate_pct", 6))
        # piper length_scale: <1 = faster speech. map +rate% to a shorter scale.
        self.length_scale = max(0.5, 1.0 - rate_pct / 100.0)

        self.fx_on = bool(getattr(t, "master", True))
        self.fx_params = {k: getattr(t, k, None) for k in ("warmth", "air", "room")}
        pres = getattr(t, "presence", None)
        if pres is not None:
            self.fx_params["comp_makeup"] = pres
        self.fx_params = {k: v for k, v in self.fx_params.items() if v is not None}
        print(f"[tts] piper LOCAL — model={mp.name} cuda={self.use_cuda} (no network, gapless)")

    def _synth(self, text):
        """Synthesize text -> (float32 mono, sample_rate), entirely locally."""
        import numpy as np

        text = (text or "").strip()
        if not text:
            return None
        syn = None
        try:
            from piper import SynthesisConfig
            syn = SynthesisConfig(length_scale=self.length_scale)
        except Exception:  # noqa: BLE001
            syn = None
        chunks, sr = [], 22050
        try:
            it = self.voice.synthesize(text, syn_config=syn) if syn is not None else self.voice.synthesize(text)
            for ch in it:
                sr = getattr(ch, "sample_rate", sr)
                arr = np.frombuffer(ch.audio_int16_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                chunks.append(arr)
        except TypeError:  # synth signature without syn_config
            for ch in self.voice.synthesize(text):
                sr = getattr(ch, "sample_rate", sr)
                arr = np.frombuffer(ch.audio_int16_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                chunks.append(arr)
        if not chunks:
            return None
        data = np.concatenate(chunks)
        if self.fx_on:
            from .voicefx import master
            data = master(data, sr, self.fx_params)
        return data, sr

    def say(self, text: str, emotion: str | None = None, should_stop=None) -> TTSDelivery:
        # local + fast → synth the WHOLE reply at once = one continuous, gapless clip
        from .audio import play, play_interruptible

        res = self._synth(text)
        if res is None:
            if not (text or "").strip():
                return TTSDelivery("piper", 0, 0)
            raise TTSSynthesisError("Piper returned no audio")
        data, sr = res
        try:
            interrupted = False
            evidence: tuple[object, ...] = ()
            if should_stop is not None:
                interrupted, evidence = _playback_result(
                    play_interruptible(data, sr, should_stop)
                )
            else:
                _ignored, evidence = _playback_result(play(data, sr))
        except Exception as exc:
            raise TTSPlaybackError(f"Piper audio playback failed: {exc}") from exc
        return TTSDelivery(
            "piper", 1, 0 if interrupted else 1, interrupted, evidence
        )

    def say_stream(self):
        return _PiperStream(self)

    def stop(self):
        import sounddevice as sd

        sd.stop()


class _PiperStream:
    """Streaming speaker for Piper — synthesizes fed sentences locally (no network),
    plays them in order, and cuts instantly on barge-in."""

    def __init__(self, tts: "PiperTTS"):
        import queue
        import threading

        self.tts = tts
        self.emotion = None
        self._interrupted = False
        self._in = queue.Queue()
        self._audio = queue.Queue(maxsize=8)
        self._synth_t = threading.Thread(target=self._synth_worker, daemon=True)
        self._play_t = threading.Thread(target=self._play_worker, daemon=True)
        self._fed_chunks = 0
        self._synthesized_chunks = 0
        self._played_chunks = 0
        self._synth_failed = False
        self._play_error: Exception | None = None
        self._playback_evidence: list[object] = []
        self._synth_t.start()
        self._play_t.start()

    def feed(self, sentence: str):
        if _speakable(sentence) and not self._interrupted:
            self._fed_chunks += 1
            self._in.put(sentence.strip())

    def interrupt(self):
        self._interrupted = True
        try:
            import sounddevice as sd
            sd.stop()
        except Exception:  # noqa: BLE001
            pass
        try:
            self._in.put_nowait(None)
        except Exception:  # noqa: BLE001
            pass

    def close(self) -> TTSDelivery:
        self._in.put(None)
        if not _finished_speaking(self):
            raise TTSPlaybackError("Piper streaming workers made no progress for 30 seconds")
        report = TTSDelivery(
            "piper", self._synthesized_chunks, self._played_chunks, self._interrupted,
            tuple(self._playback_evidence),
        )
        if self._fed_chunks == 0:
            return report          # nothing to say is not a TTS failure — see _KokoroStream.close
        if not report.interrupted:
            if self._play_error is not None:
                raise TTSPlaybackError(f"Piper stream playback failed: {self._play_error}") from self._play_error
            if self._synth_failed or report.synthesized_chunks < self._fed_chunks:
                raise TTSSynthesisError("Piper stream did not synthesize every phrase")
            if not report.delivered:
                raise TTSSynthesisError("Piper stream produced no playable audio")
        return report

    def _synth_worker(self):
        while not self._interrupted:
            s = self._in.get()
            if s is None:
                break
            res = self.tts._synth(s)
            if res is not None and not self._interrupted:
                self._synthesized_chunks += 1
                self._audio.put(res)
            elif res is None:
                self._synth_failed = True
        self._audio.put(None)

    def _play_worker(self):
        from .audio import play_interruptible

        while True:
            item = self._audio.get()
            if item is None:
                break
            if self._interrupted:
                continue
            try:
                interrupted, observed = _playback_result(
                    play_interruptible(
                        item[0], item[1], should_stop=lambda: self._interrupted
                    )
                )
                self._playback_evidence.extend(observed)
                if not interrupted:
                    self._played_chunks += 1
            except Exception as exc:  # noqa: BLE001
                self._play_error = exc
