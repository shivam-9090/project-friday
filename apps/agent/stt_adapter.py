"""LiveKit STT Adapter wrapping BAYMAX's local OpenAIWhisperSTT model."""
from __future__ import annotations

import numpy as np
from livekit.agents import stt
from livekit import rtc

# Add the backend to path to import stt
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent / "backend"))
from friday.stt import build_stt


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int = 16000) -> np.ndarray:
    """Resample raw float32 audio data to target sample rate (e.g. 16kHz for Whisper)."""
    if orig_sr == target_sr:
        return audio
    duration = len(audio) / orig_sr
    num_target_samples = int(duration * target_sr)
    return np.interp(
        np.linspace(0, len(audio) - 1, num_target_samples),
        np.arange(len(audio)),
        audio
    )


class LocalWhisperSTT(stt.STT):
    def __init__(self, cfg):
        super().__init__()
        self._engine = build_stt(cfg)
        self._label = "local-whisper-stt"

    @property
    def label(self) -> str:
        return self._label

    async def _recognize_impl(
        self,
        buffer: stt.AudioBuffer,
        *,
        language: str | None = None,
        conn_options = None,
    ) -> stt.SpeechEvent:
        """Transcribe segmented AudioBuffer using local Whisper engine."""
        frames = [buffer] if isinstance(buffer, rtc.AudioFrame) else buffer
        if not frames:
            return stt.SpeechEvent(
                type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                alternatives=[]
            )

        # 1. Accumulate all audio frames from the buffer
        # livekit.rtc.AudioFrame returns int16 data via data property
        raw_chunks = []
        sample_rate = frames[0].sample_rate
        
        for f in frames:
            # Convert int16 signed short buffer to float32 normalized range [-1.0, 1.0]
            float_chunk = np.frombuffer(f.data, dtype=np.int16).astype(np.float32) / 32768.0
            raw_chunks.append(float_chunk)

        audio_data = np.concatenate(raw_chunks)

        # 2. Resample to 16kHz for Whisper
        whisper_audio = resample_audio(audio_data, sample_rate, 16000)

        # 3. Transcribe in worker thread to prevent blocking the async loop
        import asyncio
        loop = asyncio.get_running_loop()
        text = await loop.run_in_executor(None, self._engine.transcribe, whisper_audio)
        text = (text or "").strip()

        # 4. Return SpeechEvent containing transcription
        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[
                stt.SpeechData(
                    text=text,
                    language=language or "en"
                )
            ]
        )
