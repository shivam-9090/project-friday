from __future__ import annotations

import sys
import threading
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))

from friday import audio as audio_module
from friday import tts as tts_module
from friday.assistant import Baymax
from friday_core.turn import TurnOutput


class _KokoroModel:
    def __init__(self, result=None, error: Exception | None = None):
        self.result = result
        self.error = error

    def create(self, *args, **kwargs):
        if self.error is not None:
            raise self.error
        return self.result


def _engine(model: _KokoroModel) -> tts_module.KokoroTTS:
    engine = object.__new__(tts_module.KokoroTTS)
    engine.kokoro = model
    engine.voice = "af_heart"
    engine.speed = 1.0
    engine.fx_on = False
    engine.fx_params = {}
    engine.last_error = None
    return engine


def test_kokoro_say_rejects_empty_synthesis():
    engine = _engine(_KokoroModel(result=(np.array([], dtype=np.float32), 24000)))

    with pytest.raises(tts_module.TTSSynthesisError, match="empty audio"):
        engine.say("This response must be audible.")


def test_kokoro_say_classifies_playback_failure(monkeypatch):
    engine = _engine(
        _KokoroModel(result=(np.full(480, 0.1, dtype=np.float32), 24000))
    )
    monkeypatch.setattr(
        audio_module,
        "play",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(TimeoutError("stale sink")),
    )

    with pytest.raises(tts_module.TTSPlaybackError, match="stale sink"):
        engine.say("The model produced audio but the device failed.")


def test_kokoro_stream_returns_verified_delivery(monkeypatch):
    engine = _engine(_KokoroModel())
    engine._synth_one = lambda text, speed: (
        np.full(480, 0.1, dtype=np.float32),
        24000,
    )
    monkeypatch.setattr(audio_module, "play_interruptible", lambda *args, **kwargs: False)

    stream = tts_module._KokoroStream(engine)
    stream.emotion = "happy"
    stream.feed("Verified phrase.")
    report = stream.close()

    assert report.delivered
    assert report.synthesized_chunks == 1
    assert report.played_chunks == 1
    assert report.interrupted is False


def test_kokoro_stream_rejects_zero_audio():
    engine = _engine(_KokoroModel())
    engine.last_error = RuntimeError("provider returned nothing")
    engine._synth_one = lambda text, speed: None

    stream = tts_module._KokoroStream(engine)
    stream.feed("Silent phrase.")

    with pytest.raises(tts_module.TTSSynthesisError, match="did not synthesize every phrase"):
        stream.close()


def test_edge_stream_returns_verified_delivery(monkeypatch):
    engine = SimpleNamespace(
        volume="+0%",
        voices={"en": "test", "hi": "test", "gu": "test"},
        last_error=None,
        _params=lambda emotion: ("+0%", "+0Hz"),
        _synth_one=lambda *args: (np.full(480, 0.1, dtype=np.float32), 24000),
    )
    monkeypatch.setattr(audio_module, "play_interruptible", lambda *args, **kwargs: False)

    stream = tts_module._EdgeStream(engine)
    stream.feed("Verified Edge phrase.")
    report = stream.close()

    assert report == tts_module.TTSDelivery("edge", 1, 1, False)


def test_piper_stream_returns_verified_delivery(monkeypatch):
    engine = SimpleNamespace(
        _synth=lambda text: (np.full(480, 0.1, dtype=np.float32), 22050)
    )
    monkeypatch.setattr(audio_module, "play_interruptible", lambda *args, **kwargs: False)

    stream = tts_module._PiperStream(engine)
    stream.feed("Verified Piper phrase.")
    report = stream.close()

    assert report == tts_module.TTSDelivery("piper", 1, 1, False)


def test_audio_playback_timeout_is_bounded(monkeypatch):
    stream = SimpleNamespace(active=True)
    fake_sd = SimpleNamespace(
        play=lambda *args, **kwargs: None,
        get_stream=lambda: stream,
        stop=lambda: setattr(stream, "active", False),
    )
    monkeypatch.setattr(audio_module, "_sounddevice", lambda: fake_sd)
    monkeypatch.setattr(audio_module, "_playback_deadline", lambda *args: -1.0)

    with pytest.raises(TimeoutError, match="playback exceeded"):
        audio_module.play(np.zeros(480, dtype=np.float32), 24000)
    assert stream.active is False


def test_audio_playback_returns_device_frame_and_timing_evidence(monkeypatch):
    stream = SimpleNamespace(active=False)
    fake_sd = SimpleNamespace(
        default=SimpleNamespace(device=(3, 7)),
        query_devices=lambda index, kind: {"name": "Test Speaker"},
        play=lambda *args, **kwargs: None,
        get_stream=lambda: stream,
        stop=lambda: None,
    )
    monkeypatch.setattr(audio_module, "_sounddevice", lambda: fake_sd)

    evidence = audio_module.play(np.zeros(480, dtype=np.float32), 24000)

    assert evidence.output_device == "7:Test Speaker"
    assert evidence.frames == 480
    assert evidence.channels == 1
    assert evidence.expected_seconds == pytest.approx(0.02)
    assert evidence.completed


def test_interruptible_playback_records_interruption(monkeypatch):
    stream = SimpleNamespace(active=True)
    fake_sd = SimpleNamespace(
        play=lambda *args, **kwargs: None,
        get_stream=lambda: stream,
        stop=lambda: setattr(stream, "active", False),
    )
    monkeypatch.setattr(audio_module, "_sounddevice", lambda: fake_sd)

    evidence = audio_module.play_interruptible(
        np.zeros(320, dtype=np.float32), 16000, should_stop=lambda: True
    )

    assert evidence.interrupted
    assert not evidence.completed


def _assistant_for_tts(tts, events):
    assistant = object.__new__(Baymax)
    assistant.tts = tts
    assistant._speak_lock = threading.RLock()
    assistant._harvest_think = lambda: None
    assistant._make_monitor = lambda: None
    assistant._emit = lambda kind, data: events.append((kind, data))
    assistant._parse_emotion = lambda text: ("neutral", text)
    assistant._awake_until = 0.0
    assistant._last_reply = ""
    assistant.window = 60.0
    return assistant


def test_batch_delivery_failure_keeps_visible_reply_and_emits_error(monkeypatch):
    class FailedTTS:
        def say(self, *args, **kwargs):
            raise tts_module.TTSPlaybackError("speaker unavailable")

    events = []
    assistant = _assistant_for_tts(FailedTTS(), events)
    monkeypatch.setattr("friday.assistant.logbook.timer", lambda *_: nullcontext())
    monkeypatch.setattr("friday.assistant.logbook.event", lambda *args, **kwargs: None)

    assistant._speak_locked("Visible answer")

    assert ("reply", "Visible answer") in events
    assert any(kind == "error" and "speaker unavailable" in data for kind, data in events)
    assert any(kind == "info" and "reply remains visible" in data for kind, data in events)


def test_sanitized_empty_turn_uses_deterministic_spoken_fallback(monkeypatch):
    class CapturingTTS:
        def __init__(self):
            self.spoken = []

        def say(self, text, **kwargs):
            self.spoken.append(text)
            return tts_module.TTSDelivery("kokoro", 1, 1)

    events = []
    provider = CapturingTTS()
    assistant = _assistant_for_tts(provider, events)
    monkeypatch.setattr("friday.assistant.logbook.timer", lambda *_: nullcontext())
    monkeypatch.setattr("friday.assistant.logbook.event", lambda *args, **kwargs: None)

    assistant._speak_locked(
        TurnOutput(display_text="The detailed result is on screen.", speech_text="")
    )

    assert provider.spoken == [
        "I finished that, but the details are only available on screen."
    ]
    assert ("reply", "The detailed result is on screen.") in events
    assert any(kind == "info" and "deterministic fallback" in data for kind, data in events)


def test_stream_failure_retries_final_speech_through_batch(monkeypatch):
    class FailedStream:
        emotion = None

        def __init__(self):
            self.fed = []

        def feed(self, text):
            self.fed.append(text)

        def close(self):
            raise tts_module.TTSSynthesisError("stream returned no audio")

        def interrupt(self):
            pass

    class RecoveringTTS:
        def __init__(self):
            self.stream = FailedStream()
            self.batch = []

        def say_stream(self):
            return self.stream

        def say(self, text, **kwargs):
            self.batch.append((text, kwargs))
            return tts_module.TTSDelivery("kokoro", 1, 1)

    events = []
    provider = RecoveringTTS()
    assistant = _assistant_for_tts(provider, events)
    monkeypatch.setattr("friday.assistant.logbook.timer", lambda *_: nullcontext())
    monkeypatch.setattr("friday.assistant.logbook.event", lambda *args, **kwargs: None)

    def produce(on_sentence):
        on_sentence("Recovered response.")
        return TurnOutput(
            display_text="Recovered response.",
            speech_text="Recovered response.",
        )

    reply = assistant._stream_speak(produce)

    assert reply.display_text == "Recovered response."
    assert provider.stream.fed == ["Recovered response."]
    assert provider.batch == [("Recovered response.", {"emotion": "neutral"})]
    assert any(kind == "info" and "recovered" in data for kind, data in events)


def test_resilient_tts_uses_only_configured_local_fallback(monkeypatch):
    calls = []

    class Provider:
        def __init__(self, name):
            self.name = name

        def say(self, text, **kwargs):
            calls.append(self.name)
            if self.name == "kokoro":
                raise tts_module.TTSSynthesisError("bad model output")
            return tts_module.TTSDelivery(self.name, 1, 1)

        def stop(self):
            pass

    monkeypatch.setattr(
        tts_module,
        "_build_tts_engine",
        lambda cfg, name: Provider(name),
    )
    cfg = SimpleNamespace(
        tts=SimpleNamespace(engine="kokoro", fallback_engines=["pyttsx3"])
    )

    report = tts_module.ResilientTTS(cfg).say("Local fallback response.")

    assert report.engine == "pyttsx3"
    assert calls == ["kokoro", "pyttsx3"]


def test_resilient_tts_does_not_retry_shared_playback_failure(monkeypatch):
    calls = []

    class Provider:
        def __init__(self, name):
            self.name = name

        def say(self, text, **kwargs):
            calls.append(self.name)
            raise tts_module.TTSPlaybackError("speaker route failed")

        def stop(self):
            pass

    monkeypatch.setattr(
        tts_module,
        "_build_tts_engine",
        lambda cfg, name: Provider(name),
    )
    cfg = SimpleNamespace(
        tts=SimpleNamespace(engine="kokoro", fallback_engines=["pyttsx3"])
    )

    with pytest.raises(tts_module.TTSPlaybackError, match="speaker route failed"):
        tts_module.ResilientTTS(cfg).say("Do not repeat this on the same broken sink.")
    assert calls == ["kokoro"]
