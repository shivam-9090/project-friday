"""Speech-to-text. Pluggable engines, all return lowercase text.

Default: openai-whisper (downloads weights from Azure CDN — works where
         HuggingFace is blocked; runs on the GPU).
Optional: faster-whisper (faster, but pulls models from HuggingFace).
Optional: parakeet (NVIDIA NeMo) — fastest/most accurate, see README.
"""
from __future__ import annotations

import numpy as np


def build_stt(cfg):
    engine = cfg.stt.engine.lower()
    if engine in ("openai-whisper", "whisper"):
        return OpenAIWhisperSTT(cfg)
    if engine == "faster-whisper":
        return FasterWhisperSTT(cfg)
    if engine == "parakeet":
        return ParakeetSTT(cfg)
    raise ValueError(f"unknown stt engine: {engine}")


class OpenAIWhisperSTT:
    """openai-whisper. Weights come from openaipublic.azureedge.net (not HF)."""

    def __init__(self, cfg):
        import torch
        import whisper

        self.language = None if cfg.stt.language in (None, "null") else cfg.stt.language
        self.beam_size = int(getattr(cfg.stt, "beam_size", 5))
        self.prompt = getattr(cfg.stt, "prompt", None)
        if self.prompt in (None, "null", ""):
            self.prompt = None
        want = cfg.stt.device
        device = "cuda" if (want == "cuda" and torch.cuda.is_available()) else "cpu"
        actual_device = device  # track where model actually loaded (may fall back to cpu)
        try:
            self.model = whisper.load_model(cfg.stt.model, device=device)
            print(f"[stt] openai-whisper '{cfg.stt.model}' on {device}")
        except Exception as e:  # noqa: BLE001
            print(f"[stt] {device} load failed ({e}); retrying on cpu")
            self.model = whisper.load_model(cfg.stt.model, device="cpu")
            actual_device = "cpu"   # BUG FIX: must use the ACTUAL device, not the requested one
        # fp16 only works on CUDA — if we fell back to CPU, this MUST be False
        # (previously this was `device == "cuda"` which stayed True even on CPU fallback)
        self.fp16 = actual_device == "cuda"

    def transcribe(self, audio: np.ndarray) -> str:
        result = self.model.transcribe(
            audio.astype("float32"),
            language=self.language,   # None = auto-detect (en/hi/gu)
            fp16=self.fp16,
            # accuracy: beam search, bias toward known words, no drift/bleed.
            beam_size=self.beam_size,
            initial_prompt=self.prompt,
            temperature=0.0,
            condition_on_previous_text=False,
            no_speech_threshold=0.5,
        )
        return str(result.get("text", "")).strip().lower()


class FasterWhisperSTT:
    def __init__(self, cfg):
        from faster_whisper import WhisperModel

        self.language = None if cfg.stt.language in (None, "null") else cfg.stt.language
        self.beam_size = int(getattr(cfg.stt, "beam_size", 5))
        self.prompt = getattr(cfg.stt, "prompt", None)
        if self.prompt in (None, "null", ""):
            self.prompt = None
        device = cfg.stt.device
        compute_type = cfg.stt.compute_type
        try:
            self.model = WhisperModel(cfg.stt.model, device=device, compute_type=compute_type)
            print(f"[stt] faster-whisper '{cfg.stt.model}' on {device}/{compute_type}")
        except Exception as e:  # noqa: BLE001 — graceful CPU fallback
            print(f"[stt] gpu init failed ({e}); falling back to cpu/int8")
            self.model = WhisperModel(cfg.stt.model, device="cpu", compute_type="int8")

    def transcribe(self, audio: np.ndarray) -> str:
        segments, _ = self.model.transcribe(
            audio,
            language=self.language,
            vad_filter=True,
            # accuracy: real beam search + bias toward known words (wake word,
            # names, project vocabulary) — this engine used to hardcode
            # beam_size=1 (greedy) and never passed the prompt at all, so
            # "friday" and other custom vocabulary had no help being
            # recognized, unlike the openai-whisper engine.
            beam_size=self.beam_size,
            initial_prompt=self.prompt,
            # Anti-hallucination. This engine is the ACTIVE one but was the
            # only engine missing all of these (WhisperSTT above has had them
            # all along), which is why near-silent audio came back as
            # confident sentences. Observed live 2026-08-07:
            #   [heard] shivam, boss.  start song.  shivam, boss.  shivam,
            #           boss.  shivam, boss.  shivam, boss.
            #   [heard] leh, 2 lakhs are deducted. i have become a man of the
            #           hour. how many man of the hour? ...
            #
            # condition_on_previous_text defaults to TRUE in faster-whisper and
            # is the specific cause of that first one: each decoded segment is
            # fed back as context for the next, so one spurious phrase loops
            # forever — and here it was seeded directly by initial_prompt,
            # which literally contains "shivam, boss.". The bias prompt was
            # being echoed back to us as if the user had said it.
            condition_on_previous_text=False,
            # Default is a temperature FALLBACK ladder (0.0, 0.2, ... 1.0):
            # on a failed decode it retries progressively more randomly, which
            # is precisely how silence turns into fluent invented sentences.
            temperature=0.0,
            # Drop segments the model itself scores as probably-not-speech, and
            # segments whose gzip compression ratio betrays heavy repetition.
            no_speech_threshold=0.5,
            compression_ratio_threshold=2.4,
        )
        return " ".join(s.text for s in segments).strip().lower()


class ParakeetSTT:
    """NVIDIA Parakeet TDT via NeMo. Install: pip install -U nemo_toolkit[asr]"""

    def __init__(self, cfg):
        import nemo.collections.asr as nemo_asr

        name = cfg.stt.model
        if not name or name in ("parakeet", "turbo", "nvidia/parakeet-tdt-0.6b-v3"):
            name = "stt_en_fastconformer_hybrid_large_streaming_multi"
            
        self.model = nemo_asr.models.ASRModel.from_pretrained(model_name=name)
        self.sr = int(cfg.audio.sample_rate)
        
        # Configure model for cache-aware streaming latency tuning
        try:
            if hasattr(self.model, "encoder") and hasattr(self.model.encoder, "set_default_att_context_size"):
                self.model.encoder.set_default_att_context_size([70, 13])
            if hasattr(self.model, "change_decoding_strategy"):
                # Enable FastEmit regularized decoding to lower emission latency
                fastemit_cfg = {
                    "strategy": "greedy",
                    "rnnt_decoding": {
                        "greedy": {
                            "fastemit_lambda": 0.005
                        }
                    }
                }
                self.model.change_decoding_strategy(fastemit_cfg, decoder_type='rnnt')
        except Exception as e:
            print(f"[stt] warning: could not set streaming config: {e}")
            
        self.model.eval()
        print(f"[stt] parakeet streaming model '{name}' loaded")

    def transcribe(self, audio: np.ndarray) -> str:
        import torch
        with torch.no_grad():
            # Enable return_hypotheses to retrieve confidence scores
            out = self.model.transcribe([audio], batch_size=1, return_hypotheses=True)
            hyp = out[0] if isinstance(out, list) else out
            
            text = hyp.text if hasattr(hyp, "text") else str(hyp)
            confidence = getattr(hyp, "confidence", 1.0)
            
            # Print low-confidence alert if confidence is low
            if confidence < 0.25:
                print(f"[stt] warning: low transcription confidence ({confidence:.3f}) for: '{text}'")
                
            return str(text).strip().lower()

    def transcribe_channels(self, audio: np.ndarray) -> dict[str, str]:
        import re
        text = self.transcribe(audio)
        literal = re.sub(r"[^\w\s]", "", text).lower().strip()
        
        words = text.split()
        proper_nouns = {"friday", "jarvis", "nvidia", "spotify", "google", "postgres", "redis", "python"}
        formatted_words = []
        for i, w in enumerate(words):
            clean_w = re.sub(r"[^\w]", "", w).lower()
            if clean_w in proper_nouns:
                w = w.capitalize()
            if i == 0:
                w = w.capitalize()
            formatted_words.append(w)
        formatted = " ".join(formatted_words)
        
        return {"literal": literal, "formatted": formatted}
