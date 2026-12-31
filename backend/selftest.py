"""Check each FRIDAY component independently. Run: python selftest.py

Use flags to test a single piece:
  python selftest.py --mic      # record 3s and report level
  python selftest.py --stt      # record one utterance and transcribe it
  python selftest.py --llm      # ask gpt-oss a question (with tools)
  python selftest.py --tts      # speak a test sentence
No flag = run them all.
"""
from __future__ import annotations

import sys

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from friday import config


def test_tts(cfg):
    from friday.tts import build_tts
    print("== tts ==")
    report = build_tts(cfg).say("baymax text to speech is working.")
    if not report.delivered and not report.interrupted:
        raise RuntimeError(f"TTS returned without delivery evidence: {report}")
    print(
        f"ok — engine={report.engine}, synthesized={report.synthesized_chunks}, "
        f"played={report.played_chunks}, interrupted={report.interrupted}"
    )
    for evidence in report.playback_evidence:
        describe = getattr(evidence, "log_summary", None)
        print("playback:", describe() if callable(describe) else evidence)
    print()


def test_llm(cfg):
    from friday.brain import Brain
    from friday.tools import ToolRegistry
    print("== llm (gpt-oss via ollama) ==")
    brain = Brain(cfg, ToolRegistry(cfg))
    print("reply:", brain.respond("what time is it? answer in one short sentence."))
    print("ok\n")


def test_mic(cfg):
    import numpy as np
    import sounddevice as sd
    print("== mic == recording 3s, say something...")
    sr = int(cfg.audio.sample_rate)
    rec = sd.rec(int(3 * sr), samplerate=sr, channels=1, dtype="float32")
    sd.wait()
    print(f"peak level: {float(np.abs(rec).max()):.3f}  (silence_rms={cfg.audio.silence_rms})")
    print("ok\n")


def test_stt(cfg):
    from friday.audio import Microphone
    from friday.stt import build_stt
    print("== stt == speak a sentence after the beep...")
    stt = build_stt(cfg)
    audio = Microphone(cfg).record_utterance()
    if audio is None:
        print("nothing captured (too quiet / too short)\n")
        return
    print("transcript:", stt.transcribe(audio), "\n")


if __name__ == "__main__":
    cfg = config.load()
    args = set(sys.argv[1:])
    run_all = not args
    if run_all or "--tts" in args:
        test_tts(cfg)
    if run_all or "--llm" in args:
        test_llm(cfg)
    if run_all or "--mic" in args:
        test_mic(cfg)
    if run_all or "--stt" in args:
        test_stt(cfg)
