from __future__ import annotations

import pytest as _pytest

# the phone voice part is optional: uv sync --extra realtime
_pytest.importorskip("livekit")

import asyncio

import numpy as np
import pytest
from livekit.agents import APIError
from livekit.agents.types import APIConnectOptions

from apps.agent import tts_adapter


class _FakeKokoro:
    speed = 1.0

    def __init__(self, audio: np.ndarray | None):
        self.audio = audio
        self.phrases: list[str] = []

    def _synth_one(self, text: str, speed: float):
        self.phrases.append(text)
        if self.audio is None:
            return None
        return self.audio.copy(), 24000


def test_livekit_kokoro_adapter_uses_current_chunked_stream_api(monkeypatch):
    fake = _FakeKokoro(np.full(960, 0.1, dtype=np.float32))
    monkeypatch.setattr(tts_adapter, "KokoroTTS", lambda cfg: fake)

    provider = tts_adapter.LocalKokoroTTS(object())
    assert provider.capabilities.streaming is False
    assert provider.model == "kokoro-v1.0-onnx"
    assert provider.provider == "local"

    async def collect():
        options = APIConnectOptions(max_retry=0, timeout=1.0)
        events = []
        async with provider.synthesize("First phrase. Second phrase.", conn_options=options) as stream:
            async for event in stream:
                events.append(event)
        return events

    events = asyncio.run(collect())

    # Two micro-sentences are deliberately coalesced by DeliveryPlanner so a
    # voice call does not become two tiny synthesis/playback bursts.
    assert fake.phrases == ["First phrase. Second phrase."]
    assert events
    assert sum(event.frame.duration for event in events) > 0
    assert all(event.request_id.startswith("kokoro_") for event in events)


def test_livekit_kokoro_adapter_rejects_silent_success(monkeypatch):
    fake = _FakeKokoro(None)
    monkeypatch.setattr(tts_adapter, "KokoroTTS", lambda cfg: fake)

    provider = tts_adapter.LocalKokoroTTS(object())
    async def collect_silent_stream():
        options = APIConnectOptions(max_retry=0, timeout=1.0)
        async with provider.synthesize("This must produce audio.", conn_options=options) as stream:
            async for _ in stream:
                pass

    with pytest.raises(APIError, match="no audio frames"):
        asyncio.run(collect_silent_stream())
