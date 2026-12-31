"""Voice mastering chain — turns raw neural-TTS output into a present, warm,
broadcast-grade voice instead of a flat, dry, "digital" one.

Signal flow (the same chain a vocal engineer would put on a voiceover):
    high-pass  ->  warmth (low shelf)  ->  de-harsh (mid dip)  ->  air (high shelf)
    ->  soft compression (presence / consistency)  ->  subtle room  ->  peak limiter

Pure numpy + scipy, fast enough to run per sentence (~a few ms on a 2-4s clip),
so it slots straight into the streaming TTS pipeline with no extra latency.

Why each stage matters for an assistant you hear all day:
  • high-pass        removes sub-bass rumble the voice doesn't need -> cleaner.
  • warmth low-shelf gentle body around 190 Hz -> sounds human, not thin/tinny.
  • de-harsh dip     tames the boxy 3 kHz region -> easy on the ears long-term.
  • air high-shelf    a touch of >7 kHz sparkle -> clarity, "expensive" sheen.
  • compression       evens out level + pushes the voice FORWARD/present.
  • room              a hair of early reflections -> she's *in the room*, not flat.
  • limiter           consistent loudness, never clips.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

# Tuned for a calm, confident, female assistant voice (per voice.md). All of these
# can be overridden from config.yaml -> tts.master.
DEFAULT = dict(
    hpf=80.0,            # Hz, high-pass corner
    warmth=2.5,          # dB low-shelf boost (body)
    warmth_hz=190.0,
    deharsh=-1.6,        # dB mid dip (tame boxiness)
    deharsh_hz=3100.0,
    air=3.0,             # dB high-shelf boost (clarity/sheen)
    air_hz=7200.0,
    comp_thresh=-20.0,   # dB, compressor threshold
    comp_ratio=2.5,      # :1
    comp_makeup=3.5,     # dB make-up gain
    comp_release=0.10,   # s
    room=0.07,           # 0..~0.2 early-reflection wet amount (0 disables)
    ceiling=0.94,        # peak ceiling (limiter)
)


# ── RBJ biquad cookbook filters (applied with fast C lfilter) ─────────────────
def _biquad(x, b0, b1, b2, a0, a1, a2):
    return lfilter([b0 / a0, b1 / a0, b2 / a0], [1.0, a1 / a0, a2 / a0], x)


def _hpf(x, sr, f0, q=0.707):
    w0 = 2 * np.pi * f0 / sr; c = np.cos(w0); s = np.sin(w0); al = s / (2 * q)
    return _biquad(x, (1 + c) / 2, -(1 + c), (1 + c) / 2, 1 + al, -2 * c, 1 - al)


def _low_shelf(x, sr, f0, gain_db, s=0.9):
    A = 10 ** (gain_db / 40); w0 = 2 * np.pi * f0 / sr; c = np.cos(w0); sn = np.sin(w0)
    al = sn / 2 * np.sqrt((A + 1 / A) * (1 / s - 1) + 2); t = 2 * np.sqrt(A) * al
    return _biquad(x,
        A * ((A + 1) - (A - 1) * c + t), 2 * A * ((A - 1) - (A + 1) * c), A * ((A + 1) - (A - 1) * c - t),
        (A + 1) + (A - 1) * c + t, -2 * ((A - 1) + (A + 1) * c), (A + 1) + (A - 1) * c - t)


def _high_shelf(x, sr, f0, gain_db, s=0.9):
    A = 10 ** (gain_db / 40); w0 = 2 * np.pi * f0 / sr; c = np.cos(w0); sn = np.sin(w0)
    al = sn / 2 * np.sqrt((A + 1 / A) * (1 / s - 1) + 2); t = 2 * np.sqrt(A) * al
    return _biquad(x,
        A * ((A + 1) + (A - 1) * c + t), -2 * A * ((A - 1) + (A + 1) * c), A * ((A + 1) + (A - 1) * c - t),
        (A + 1) - (A - 1) * c + t, 2 * ((A - 1) - (A + 1) * c), (A + 1) - (A - 1) * c - t)


def _peak(x, sr, f0, q, gain_db):
    A = 10 ** (gain_db / 40); w0 = 2 * np.pi * f0 / sr; c = np.cos(w0); sn = np.sin(w0); al = sn / (2 * q)
    return _biquad(x, 1 + al * A, -2 * c, 1 - al * A, 1 + al / A, -2 * c, 1 - al / A)


# ── dynamics + space ─────────────────────────────────────────────────────────
def _compress(x, sr, thresh_db, ratio, makeup_db, release):
    """Smooth feed-forward compressor: evens out level and makes the voice sit
    forward/present. Release-smoothed envelope, near-instant attack."""
    a = np.exp(-1.0 / (max(release, 1e-3) * sr))
    env = lfilter([1 - a], [1.0, -a], np.abs(x))
    env_db = 20 * np.log10(env + 1e-9)
    over = np.maximum(0.0, env_db - thresh_db)
    gain_db = over * (1.0 / ratio - 1.0) + makeup_db   # reduce loud parts, lift overall
    return x * (10 ** (gain_db / 20.0))


def _room(x, sr, wet):
    """A few low early reflections — enough to feel 'in the room', not a hall.
    Early reflections (not a long tail) keep the voice present, not distant."""
    taps = [(0.0091, 0.55), (0.0137, 0.42), (0.0210, 0.30), (0.0295, 0.20)]
    out = x.astype(np.float32).copy()
    for dt, g in taps:
        d = int(dt * sr)
        if d < len(x):
            out[d:] += (x[:-d] * (g * wet)).astype(np.float32)
    return out


def _limit(x, ceiling):
    peak = float(np.max(np.abs(x))) + 1e-9
    if peak > ceiling:
        x = x * (ceiling / peak)
    return x


def master(samples, sr, params=None):
    """Run the full mastering chain. `samples` may be mono or stereo float32;
    returns mono float32. Falls back to the input unchanged on any failure so
    TTS never breaks because of audio processing."""
    p = dict(DEFAULT)
    if params:
        p.update({k: v for k, v in params.items() if v is not None})
    try:
        x = np.asarray(samples, dtype=np.float32)
        if x.ndim > 1:
            x = x.mean(axis=1)
        if x.size < 32:
            return x
        x = _hpf(x, sr, p["hpf"])
        if p["warmth"]:
            x = _low_shelf(x, sr, p["warmth_hz"], p["warmth"])
        if p["deharsh"]:
            x = _peak(x, sr, p["deharsh_hz"], 1.1, p["deharsh"])
        if p["air"]:
            x = _high_shelf(x, sr, p["air_hz"], p["air"])
        x = _compress(x, sr, p["comp_thresh"], p["comp_ratio"], p["comp_makeup"], p["comp_release"])
        if p["room"] > 0:
            x = _room(x, sr, p["room"])
        x = _limit(x, p["ceiling"])
        return np.nan_to_num(x).astype(np.float32)
    except Exception as e:  # noqa: BLE001 — never break TTS over a DSP hiccup
        print(f"[voicefx] mastering skipped ({e})")
        return np.asarray(samples, dtype=np.float32)
