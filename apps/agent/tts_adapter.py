"""LiveKit TTS adapter wrapping BAYMAX's local Kokoro model.

This module targets the installed LiveKit Agents 1.x API.  A previous version
implemented an older private hook and could complete a phone turn without ever
creating a valid LiveKit audio stream.
"""
from __future__ import annotations

import uuid
import numpy as np
from livekit.agents import tts
from livekit.agents.types import APIConnectOptions, DEFAULT_API_CONNECT_OPTIONS

# Add the backend to path to import tts
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent / "backend"))
from friday.tts import KokoroTTS
from friday.delivery import DeliveryPlanner


class KokoroChunkedStream(tts.ChunkedStream):
    def __init__(
        self,
        text: str,
        engine: KokoroTTS,
        planner: DeliveryPlanner,
        owner: "LocalKokoroTTS",
        conn_options: APIConnectOptions,
    ):
        super().__init__(tts=owner, input_text=text, conn_options=conn_options)
        self.engine = engine
        self.planner = planner

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        """Synthesize phrase-buffered PCM through LiveKit's audio emitter.

        The emitter owns frame sizing and raises when non-empty text produces no
        audio, preventing a synthesis failure from masquerading as a successful
        but silent phone response.
        """
        plan = self.planner.plan(self.input_text)

        output_emitter.initialize(
            request_id="kokoro_" + uuid.uuid4().hex[:12],
            sample_rate=24000,
            num_channels=1,
            mime_type="audio/pcm",
            frame_size_ms=20,
        )

        for phrase in plan.phrases:
            # LiveKit 1.6's ChunkedStream/AudioEmitter lifecycle deadlocks when
            # this custom provider awaits the default executor before pushing
            # PCM. Phone replies are deliberately capped to one short sentence,
            # so keep this request synchronous for correctness. A dedicated
            # process-backed provider can restore off-loop synthesis later.
            res = self.engine._synth_one(phrase.tts_text, self.engine.speed)
            if res is None:
                continue

            samples, sr = res
            if sr != 24000:
                raise RuntimeError(f"unexpected Kokoro sample rate: {sr}")
            # Normalize float32 samples to signed 16-bit PCM range [-32768, 32767]
            pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
            output_emitter.push(pcm.tobytes())

        # Match LiveKit's provider contract: release buffered PCM before the
        # base ChunkedStream closes the segment and verifies its duration.
        output_emitter.flush()


class LocalKokoroTTS(tts.TTS):
    def __init__(self, cfg):
        super().__init__(
            # Kokoro accepts a complete text request. It does not implement
            # LiveKit's incremental text-input stream API.
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=24000,
            num_channels=1
        )
        self._engine = KokoroTTS(cfg)
        self._planner = DeliveryPlanner.from_config(getattr(cfg, "tts", None))
        self._label = "local-kokoro-tts"

    @property
    def label(self) -> str:
        return self._label

    @property
    def model(self) -> str:
        return "kokoro-v1.0-onnx"

    @property
    def provider(self) -> str:
        return "local"

    def synthesize(
        self,
        text: str,
        *,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> tts.ChunkedStream:
        """Route synthesis request to our custom Kokoro stream."""
        return KokoroChunkedStream(
            text, self._engine, self._planner, self, conn_options
        )

    async def aclose(self) -> None:
        """The local ONNX provider has no network resources to close."""
