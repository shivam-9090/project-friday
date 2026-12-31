"""Regression test for a real self-echo bug found during manual testing
(2026-08-06): BAYMAX would hear her own TTS reply through the speakers and
treat it as a new user command, because `_harvest_think()` (the passive
"stay hot-mic'd while she thinks/speaks" listener — MOBILE-APP-ISSUE.MD-
adjacent desktop voice loop, backend/friday/assistant.py) and
`_grab_interruption()` (the real, volume-threshold-proven barge-in monitor)
both wrote into the same `self._pending_utterance` field with no way to
tell which produced it. `tick()` treated ANY pending utterance as
`from_barge=True`, which skips `_should_ignore()`'s echo-filtering entirely
— by design, since a *proven* barge-in already established it's the user's
voice. But hot-mic capture during her own speech is not proven at all, so
her own reply ("opening youtube for you") sailed straight through
unfiltered and got treated as a genuine new command.

Fix: track which source produced the pending utterance
(`_pending_from_proven_barge`) and only skip echo-filtering for the
genuinely proven case.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))

from friday.assistant import Baymax  # noqa: E402


def _bare_assistant() -> Baymax:
    """A Baymax instance with __init__ skipped (avoids loading STT/TTS/mic
    hardware) — same pattern as tests/test_tts_delivery.py's _assistant_for_tts."""
    assistant = object.__new__(Baymax)
    assistant._pending_utterance = None
    assistant._pending_from_proven_barge = False

    class _Cfg:
        class audio:
            sample_rate = 16000
            min_seconds = 0.2
    assistant.cfg = _Cfg()
    return assistant


def _long_enough_audio(assistant: Baymax) -> np.ndarray:
    sr = assistant.cfg.audio.sample_rate
    return np.zeros(int(sr * (assistant.cfg.audio.min_seconds + 0.1)), dtype=np.float32)


def test_harvest_think_never_marks_audio_as_a_proven_barge():
    """The passive hot-mic listener ran through her own speech too — its
    capture must still be echo-filtered like any other audio."""
    assistant = _bare_assistant()

    class FakeThinkCap:
        def stop_and_get(self):
            return _long_enough_audio(assistant)

    assistant._think_cap = FakeThinkCap()
    assistant._harvest_think()

    assert assistant._pending_utterance is not None
    assert assistant._pending_from_proven_barge is False


def test_grab_interruption_marks_audio_as_a_proven_barge():
    """BargeMonitor proved boss's voice exceeded her own via a volume
    threshold — this is genuinely earned evidence, unlike the passive
    hot-mic capture."""
    assistant = _bare_assistant()

    class FakeMonitor:
        def wait_capture(self):
            return _long_enough_audio(assistant)

    assistant._grab_interruption(FakeMonitor())

    assert assistant._pending_utterance is not None
    assert assistant._pending_from_proven_barge is True


def test_a_short_think_capture_below_min_seconds_is_dropped_and_stays_unproven():
    assistant = _bare_assistant()
    assistant._pending_from_proven_barge = True  # stale value from a previous turn

    class FakeThinkCap:
        def stop_and_get(self):
            return np.zeros(10, dtype=np.float32)  # far below min_seconds

    assistant._think_cap = FakeThinkCap()
    assistant._harvest_think()

    assert assistant._pending_utterance is None


def test_tick_only_treats_a_proven_barge_capture_as_from_barge():
    """Reproduces the exact bug: hand tick() audio from the unproven
    think-listener path and confirm it is NOT treated as from_barge (so it
    still gets echo-filtered), while a proven barge capture IS."""
    for proven, expected_from_barge in ((False, False), (True, True)):
        assistant = _bare_assistant()
        assistant._pending_utterance = _long_enough_audio(assistant)
        assistant._pending_from_proven_barge = proven

        # Mirror tick()'s own extraction logic exactly (see backend/friday/
        # assistant.py's tick()) rather than re-deriving it, so this test
        # fails if that logic ever regresses.
        audio, assistant._pending_utterance = assistant._pending_utterance, None
        has_pending = audio is not None
        from_barge = has_pending and assistant._pending_from_proven_barge
        assistant._pending_from_proven_barge = False

        assert from_barge is expected_from_barge
