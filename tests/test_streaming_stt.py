from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

# Add backend and workspace root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))
sys.path.append(str(ROOT_DIR))

import pytest
import numpy as np

from friday.stt import ParakeetSTT, FasterWhisperSTT

# Loading a real model onto the GPU (Parakeet, or faster-whisper below) has
# repeatedly OOM'd this suite when another process (a separate AI project on
# this machine) was already holding VRAM. A plain `pytest tests/` must never
# touch the GPU — only opt in explicitly when it's confirmed free, same
# pattern as tests/test_live_e2e_smoke.py.
_OPTED_IN = os.getenv("FRIDAY_RUN_LIVE_GPU_TESTS", "").strip().lower() in ("1", "true", "yes")
skip_no_gpu_optin = pytest.mark.skipif(
    not _OPTED_IN,
    reason="opt-in only — set FRIDAY_RUN_LIVE_GPU_TESTS=1 when the GPU is free to load a real model",
)


@skip_no_gpu_optin
def test_parakeet_streaming_init():
    cfg = MagicMock()
    cfg.stt.model = "stt_en_fastconformer_hybrid_large_streaming_multi"
    cfg.audio.sample_rate = 16000

    stt = ParakeetSTT(cfg)
    assert stt.model is not None
    assert stt.sr == 16000

    # Test with dummy audio (1 second of silence)
    dummy_audio = np.zeros(16000, dtype=np.float32)
    transcript = stt.transcribe(dummy_audio)
    assert isinstance(transcript, str)

    # Test transcribe_channels
    channels = stt.transcribe_channels(dummy_audio)
    assert "literal" in channels
    assert "formatted" in channels
    assert isinstance(channels["literal"], str)
    assert isinstance(channels["formatted"], str)


# ── FasterWhisperSTT: beam_size/prompt wiring (fast, mocked, always runs) ──
#
# This engine used to hardcode beam_size=1 (greedy decoding) and never passed
# initial_prompt at all — even though config.yaml documents `prompt` as
# "used by whisper engines only", implying both whisper engines honor it.
# Only OpenAIWhisperSTT actually did. That meant custom vocabulary (the wake
# word "baymax", names, project terms) had zero help being recognized on
# this engine, unlike openai-whisper.

def _make_faster_whisper_cfg(beam_size=5, prompt="baymax. shivam, boss."):
    cfg = MagicMock()
    cfg.stt.language = "en"
    cfg.stt.beam_size = beam_size
    cfg.stt.prompt = prompt
    cfg.stt.device = "cpu"
    cfg.stt.compute_type = "int8"
    cfg.stt.model = "large-v3"
    return cfg


def test_faster_whisper_passes_configured_beam_size_and_prompt():
    cfg = _make_faster_whisper_cfg(beam_size=5, prompt="baymax. shivam, boss.")

    with patch("faster_whisper.WhisperModel") as MockModel:
        mock_instance = MagicMock()
        mock_instance.transcribe.return_value = ([], None)
        MockModel.return_value = mock_instance

        stt = FasterWhisperSTT(cfg)
        stt.transcribe(np.zeros(16000, dtype=np.float32))

        _, kwargs = mock_instance.transcribe.call_args
        assert kwargs["beam_size"] == 5
        assert kwargs["initial_prompt"] == "baymax. shivam, boss."


def test_faster_whisper_defaults_beam_size_to_five_when_unset():
    cfg = MagicMock()
    cfg.stt.language = "en"
    cfg.stt.device = "cpu"
    cfg.stt.compute_type = "int8"
    cfg.stt.model = "large-v3"
    del cfg.stt.beam_size  # simulate an unconfigured attribute
    cfg.stt.prompt = None

    with patch("faster_whisper.WhisperModel") as MockModel:
        mock_instance = MagicMock()
        mock_instance.transcribe.return_value = ([], None)
        MockModel.return_value = mock_instance

        stt = FasterWhisperSTT(cfg)
        assert stt.beam_size == 5


def test_faster_whisper_treats_null_and_empty_prompt_as_none():
    for blank in (None, "", "null"):
        cfg = _make_faster_whisper_cfg(prompt=blank)
        with patch("faster_whisper.WhisperModel") as MockModel:
            MockModel.return_value = MagicMock()
            stt = FasterWhisperSTT(cfg)
            assert stt.prompt is None


@skip_no_gpu_optin
def test_faster_whisper_large_v3_loads_and_transcribes_on_gpu():
    """The user asked to switch to a larger, more accurate model given the
    GPU headroom (Parakeet was repeatedly mishearing the wake word live).
    Confirms the actual configured engine/model loads and runs for real."""
    cfg = MagicMock()
    cfg.stt.language = "en"
    cfg.stt.beam_size = 5
    cfg.stt.prompt = "baymax. shivam, boss. ollama, gpt-oss, mcp, obsidian, chromadb, rtx 5090."
    cfg.stt.device = "cuda"
    cfg.stt.compute_type = "float16"
    cfg.stt.model = "large-v3"

    stt = FasterWhisperSTT(cfg)
    assert stt.model is not None

    dummy_audio = np.zeros(16000, dtype=np.float32)
    transcript = stt.transcribe(dummy_audio)
    assert isinstance(transcript, str)
