#!/usr/bin/env python
"""Check the microphone and speakers before blaming the assistant.

    python scripts/audio_check.py            listen, transcribe, speak back
    python scripts/audio_check.py --seconds 8
    python scripts/audio_check.py --no-speak listen and transcribe only
    python scripts/audio_check.py --devices  just list what is available

Written because two separate silent-assistant reports turned out to be the
audio path rather than the assistant. The first was a microphone delivering
digital silence — frames arriving at the right rate with a peak of exactly
0.000000, which every counter in the system reported as healthy. The second
was her own voice coming back through the speakers and being answered as if it
were the user.

So this checks the three things that are actually true or false, in order, and
says which one failed:

    1. is a capture device open and delivering sound (not silence)
    2. does the recogniser turn that sound into the words you said
    3. does the speaker play, and can the microphone hear it

That last one matters more than it looks. If the microphone can hear the
speakers, self-echo is a live risk and headphones are the fix — which is why
this reports the bleed level rather than just passing.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("ORT_LOGGING_LEVEL", "3")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

import numpy as np  # noqa: E402
import sounddevice as sd  # noqa: E402

#: A room has a noise floor. Digital silence is 0.0 to the bit, and the
#: difference is the whole of check 1.
SILENT_PEAK = 1e-6
#: Below this a microphone is technically working and practically useless.
QUIET_RMS = 0.002


def _rms(x) -> float:
    return float(np.sqrt(np.mean(np.square(x)) + 1e-12))


def devices() -> None:
    print("\naudio devices")
    default_in, default_out = sd.default.device
    for i, d in enumerate(sd.query_devices()):
        if not (d["max_input_channels"] or d["max_output_channels"]):
            continue
        marks = ("<- default in " if i == default_in else "") + \
                ("<- default out" if i == default_out else "")
        print(f"  {i:3d}  in={d['max_input_channels']:<3d} "
              f"out={d['max_output_channels']:<3d} {d['name'][:44]:46s}{marks}")


def listen(seconds: float, rate: int) -> np.ndarray | None:
    print(f"\n1. listening for {seconds:.0f}s — say something")
    baseline = _rms(sd.rec(int(0.7 * rate), samplerate=rate, channels=1,
                           dtype="float32")[:, 0]) if not sd.wait() else 0.0

    recording = sd.rec(int(seconds * rate), samplerate=rate, channels=1,
                       dtype="float32")
    for remaining in range(int(seconds), 0, -1):
        time.sleep(1)
        print(f"   {remaining:2d}s ", end="\r", flush=True)
    sd.wait()
    audio = recording[:, 0]

    level, peak = _rms(audio), float(np.abs(audio).max())
    print(f"   RMS {level:.6f}   peak {peak:.6f}   (room {baseline:.6f})")

    if peak <= SILENT_PEAK:
        print("   FAILED — the device is delivering DIGITAL SILENCE, not a")
        print("   quiet room. It is open and producing frames, which is why")
        print("   nothing downstream notices. Check a physical mute switch,")
        print("   and that the default source is the device you are speaking")
        print("   into:  pactl get-default-source")
        return None
    if level < QUIET_RMS:
        print(f"   WARNING — very quiet (RMS {level:.6f}). The recogniser will")
        print("   struggle. Check input gain, or move the microphone closer.")
    else:
        print("   ok — sound is arriving")
    return audio


def transcribe(audio, rate: int) -> str:
    print("\n2. transcribing")
    from friday import config
    from friday.stt import build_stt

    cfg = config.load(str(ROOT / "backend" / "config.yaml"))
    started = time.time()
    text = (build_stt(cfg).transcribe(audio) or "").strip()
    print(f"   {time.time() - started:.2f}s")
    if not text:
        print("   FAILED — sound arrived and no words came out. If the level")
        print("   above was healthy, this is the recogniser, not the mic.")
    else:
        print(f"   heard: {text!r}")
    return text


def speak_and_listen(text: str, rate: int) -> None:
    """Play a reply and record at the same time, to measure speaker bleed."""
    print("\n3. speaking, and listening to how much of it comes back")
    from friday import config
    from friday.tts import build_tts

    cfg = config.load(str(ROOT / "backend" / "config.yaml"))
    tts = build_tts(cfg)
    engine = tts._provider(str(getattr(cfg.tts, "engine", "kokoro")))
    out = engine._synth_one(text, float(getattr(cfg.tts, "kokoro_speed", 1.0) or 1.0))
    if out is None:
        print("   FAILED — the speech engine produced nothing to play.")
        return
    samples, sr = out

    quiet = sd.rec(int(0.7 * rate), samplerate=rate, channels=1, dtype="float32")
    sd.wait()
    room = _rms(quiet[:, 0])

    # playrec is one duplex stream. Separate play and rec threads on the same
    # device crashed this process with a native double-free.
    heard = sd.playrec(samples, samplerate=sr, channels=1, dtype="float32")
    sd.wait()
    bleed = _rms(heard[:, 0])
    ratio = bleed / max(room, 1e-9)

    print(f"   said: {text!r}")
    print(f"   mic during playback: RMS {bleed:.6f} ({ratio:.1f}x the room)")
    if ratio < 1.6:
        print("   ok — the microphone cannot hear the speakers. Self-echo is")
        print("   not a risk in this setup.")
    else:
        print("   WARNING — the microphone CAN hear her. She may transcribe her")
        print("   own voice and answer it. Headphones remove this entirely;")
        print("   otherwise the source gate is the only thing standing between")
        print("   you and a conversation she has with herself.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument("--rate", type=int, default=16000)
    parser.add_argument("--no-speak", action="store_true")
    parser.add_argument("--devices", action="store_true")
    args = parser.parse_args()

    devices()
    if args.devices:
        return 0

    audio = listen(args.seconds, args.rate)
    if audio is None:
        return 1
    text = transcribe(audio, args.rate)
    if not args.no_speak:
        speak_and_listen(text or "i can hear you, boss.", args.rate)

    print("\ndone.")
    return 0 if text else 1


if __name__ == "__main__":
    raise SystemExit(main())
