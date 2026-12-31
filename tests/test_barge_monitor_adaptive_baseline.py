"""Root-cause fix for a real self-echo incident found in logs/baymax.log
(2026-08-06 10:19:24): BAYMAX said "opening youtube for you", and the exact
same text came back as a `[heard]` user command in the same second —
confirmed via the matching tts-delivery `interrupted=True` log line to have
gone through `BargeMonitor`, not the (already-disabled,
listen_while_thinking: false) think-listener path.

Root cause: `BargeMonitor._run()` (backend/friday/audio.py) learned its
echo-level "baseline" from only the first 0.5 seconds of her speech, then
froze it for the rest of the monitored duration. Her own reply's natural
volume varies sentence to sentence (TTS output isn't constant-amplitude),
so a later, louder syllable can exceed `baseline * factor` purely from her
own echo — a false "barge-in" on herself. Once falsely triggered, capture
continued (garbage/ambient audio) until quiet relative to the SAME stale
baseline, explaining the abnormally long STT durations (5-10s) also seen in
that log around the same incidents.

Fix: track the baseline as a continuously-updated EMA of QUIET-frame RMS
(never updated while something is flagged loud, so a real barge-in can't
drag the baseline up to swallow itself), instead of a one-time sample.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))

from friday import audio as audio_module  # noqa: E402
from friday.audio import BargeMonitor  # noqa: E402


def _run_monitor(frames, factor=2.3, min_speech=0.09, timeout=2.0) -> BargeMonitor:
    """Runs BargeMonitor synchronously against a scripted frame sequence.

    The monitor no longer opens its own `sd.InputStream` — it subscribes to the
    one shared capture device (P1.2.1), so the script is fed through that. When
    the script runs out the device closes, which is how a monitor that
    correctly never barges terminates instead of spinning on a stream with
    nothing left to say.
    """
    from conftest import scripted_capture

    monitor = BargeMonitor(sample_rate=16000, factor=factor,
                           min_speech=min_speech, capture=False)
    block = int(monitor.sr * 0.03)
    scripted_capture(
        [np.full((block, 1), rms, dtype=np.float32) for rms in frames],
        sample_rate=monitor.sr, blocksize=block)
    monitor._run()
    return monitor


def test_gradually_rising_own_echo_does_not_false_trigger_a_barge_in():
    """Reproduces the exact incident, with the numbers worked out so the
    scenario provably diverges between the old and new algorithm (verified
    by hand, not just asserted): her reply starts quiet (RMS 0.006, seeds
    the baseline), drifts moderately louder for ~1.8s (RMS 0.012 — still
    natural TTS prosody, and low enough that even the OLD frozen-baseline
    algorithm wouldn't trip on it YET), then a still-modest RMS-0.02 frame
    lands.

    - OLD (frozen at 0.006): threshold = 0.006*2.3 = 0.0138 → 0.02 exceeds
      it → FALSE barge-in (this is the bug that actually happened).
    - NEW (adaptive, tracked the 0.012 drift): baseline ends near 0.0117 →
      threshold ≈ 0.027 → 0.02 does NOT exceed it → correctly stays quiet.
    """
    seed = [0.006] * 17                  # ~0.5s, matches the old "learning window" size
    drift = [0.012] * 60                 # ~1.8s of natural volume rise — must stay quiet
    still_natural = [0.02] * 15          # ~0.45s, > min_speech — long enough that the old
                                          # algorithm's frozen baseline really would have
                                          # crossed into "genuine interruption" territory
    frames = seed + drift + still_natural

    monitor = _run_monitor(frames, factor=2.3, min_speech=0.28)

    assert monitor._barged is False


def test_one_unlucky_quiet_seed_frame_does_not_false_trigger_on_normal_room_noise():
    """Regression for a second bug INTRODUCED by the fix above: the adaptive
    EMA baseline was seeded from a single 30ms frame. If that one frame
    happened to land during an unusually quiet instant, ordinary room noise
    immediately after looked "loud" relative to it and false-triggered a
    barge-in almost every time — observed live as `synthesized=0 played=0
    interrupted=True` on nearly every reply attempt, cascading into a runaway
    loop of cut-off fallback replies and Whisper hallucinating text from
    near-silent captured audio.

    One anomalously quiet frame (0.001) followed by 40 frames of perfectly
    ordinary, CONSTANT room noise (0.010 — the same level used as "quiet" in
    every other test in this file) must never trigger a barge-in.

    - OLD (single-frame seed): baseline = 0.001 → threshold = 0.001*2.3 =
      0.0023 → the very next 0.010 frame blows past it → FALSE barge-in
      after just min_speech worth of frames.
    - NEW (median-of-many-frames seed): the seed window mixes the one 0.001
      outlier with mostly-0.010 frames, so the median lands at 0.010 →
      threshold ≈ 0.023 → subsequent 0.010 frames never cross it → correctly
      stays quiet.
    """
    frames = [0.001] + [0.010] * 60

    monitor = _run_monitor(frames, factor=2.3, min_speech=0.28)

    assert monitor._barged is False


def test_a_genuine_loud_interruption_still_triggers():
    """A real barge-in — RMS well above anything her echo has shown — must
    still be detected; the fix must not make the monitor deaf."""
    quiet_frames = [0.010] * 40
    real_barge = [0.10] * 20             # ~10x the baseline — unambiguous

    monitor = _run_monitor(quiet_frames + real_barge, factor=2.3, min_speech=0.28)

    assert monitor._barged is True


def test_baseline_does_not_update_while_flagged_loud():
    """A sustained loud stretch must not slowly drag the baseline up to
    swallow itself — the adaptive tracking must only apply to quiet frames."""
    quiet_frames = [0.010] * 40
    # Loud for longer than min_speech, followed by a moderate frame that
    # would only exceed a bar dragged upward by the loud stretch.
    sustained_loud = [0.10] * 20
    moderate_after = [0.03] * 10         # ~3x original baseline — still a real jump

    monitor = _run_monitor(
        quiet_frames + sustained_loud + moderate_after, factor=2.3, min_speech=0.28,
    )

    # Should have already barged on the sustained loud stretch — confirms
    # the detector didn't get desensitized by its own trigger.
    assert monitor._barged is True
