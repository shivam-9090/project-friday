"""Without a microphone the voice loop must slow down, not flood the log."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "backend"))

from server import ListenRetry  # noqa: E402


def test_the_same_error_is_shown_once_and_retried_slowly():
    retry = ListenRetry()
    shown = [retry.failed(OSError("no sound server")) for _ in range(8)]
    assert shown == [True] + [False] * 7
    assert retry.wait == ListenRetry.SLOWEST


def test_a_different_error_is_shown():
    retry = ListenRetry()
    retry.failed(OSError("no sound server"))
    assert retry.failed(OSError("device unplugged"))


def test_it_is_quick_again_once_listening_works():
    retry = ListenRetry()
    retry.failed(OSError("no sound server"))
    retry.worked()
    assert retry.wait == ListenRetry.READY
    assert retry.failed(OSError("no sound server"))
