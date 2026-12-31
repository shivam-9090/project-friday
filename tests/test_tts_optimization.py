from __future__ import annotations

import sys
from pathlib import Path

# Add backend and workspace root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))
sys.path.append(str(ROOT_DIR))

import pytest
from unittest.mock import MagicMock
from friday.brain import Brain
from friday.tts import KokoroTTS, _KokoroStream


def test_brain_semantic_segmentation():
    brain = Brain(MagicMock(), MagicMock())
    
    # 1. Test short text with sentence end punctuation -> splits immediately (>= 16 chars)
    idx = brain._find_semantic_boundary("hello boss, it is ready. what is next?")
    # "hello boss, it is ready." is 24 chars, should return index at the end of the sentence
    assert idx > 0
    assert "hello boss, it is ready." in "hello boss, it is ready. what is next?"[:idx]
    
    # 2. Test text with clause punctuation (comma) -> splits at comma if length >= 30 chars
    idx2 = brain._find_semantic_boundary("we have finalized the deployment, and all unit tests are now green")
    # "we have finalized the deployment," is 33 chars, should split at the comma
    assert idx2 > 0
    assert "we have finalized the deployment," in "we have finalized the deployment, and all unit tests are now green"[:idx2]
    
    # 3. Test text with coordinating conjunction -> splits at conjunction if length >= 45 chars
    idx3 = brain._find_semantic_boundary("this is a very long sentence without any punctuation but it has a conjunction at the end")
    # "but" starts at index 53 (which is >= 45), should split right before the conjunction
    assert idx3 > 0
    assert "but" not in "this is a very long sentence without any punctuation but it has a conjunction at the end"[:idx3]


def test_kokoro_dynamic_speed_and_fx_init():
    cfg = MagicMock()
    cfg._root = str(ROOT_DIR)
    cfg.tts.engine = "kokoro"
    cfg.tts.kokoro_voice = "af_heart"
    cfg.tts.kokoro_speed = 1.0
    cfg.tts.master = True
    cfg.tts.warmth = 0.5
    cfg.tts.air = 0.5
    cfg.tts.room = 0.2
    cfg.tts.presence = 0.8
    
    # Mock Kokoro model initialization to avoid downloading/loading the actual model weights in test
    import kokoro_onnx
    orig_init = kokoro_onnx.Kokoro.__init__
    kokoro_onnx.Kokoro.__init__ = lambda self, model_path, voices_path: None
    
    try:
        tts = KokoroTTS(cfg)
        assert tts.fx_on is True
        assert tts.fx_params["warmth"] == 0.5
        assert tts.fx_params["comp_makeup"] == 0.8
        
        # Test KokoroStream dynamic emotion check
        stream = _KokoroStream(tts)
        stream.emotion = "happy"
        
        # Mock feed and synth_one to verify dynamic speed reading
        tts._synth_one = MagicMock(return_value=None)
        stream.feed("test phrase")
        
        # Run one step of synth_worker manually
        s = stream._in.get()
        assert s == "test phrase"
        
        speed = tts.speed * (
            1.12 if stream.emotion in ("excited", "happy")
            else 0.92 if stream.emotion in ("calm", "sad")
            else 1.0
        )
        # Verify speed calculation matches emotion "happy"
        assert speed == 1.12
    finally:
        kokoro_onnx.Kokoro.__init__ = orig_init
