"""Regression: Baymax._strip_wake / tick()'s wake check used plain
substring search (`text.find(self.wake)` / `self.wake in text`). Harmless
with the old "baymax" default (unlikely to appear inside another word),
but the default is now "hey" (backend/config.yaml) — a literal substring
of "they", "obey", "whey", "grey"... Any sentence containing one of those
words would false-trigger a wake.

Mirrors the equivalent mobile fix (WakeWordMatcher /
tests/... WakeWordMatcherTest.kt) on the desktop side.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))

from friday.assistant import Baymax  # noqa: E402


def _bare_assistant(wake: str = "hey") -> Baymax:
    """A Baymax instance with __init__ skipped (avoids loading STT/TTS/mic
    hardware) — same pattern as tests/test_tts_delivery.py's
    _assistant_for_tts and tests/test_echo_filter_barge_source.py."""
    import re

    assistant = object.__new__(Baymax)
    assistant.wake = wake.lower()
    assistant._wake_re = re.compile(r"\b" + re.escape(assistant.wake) + r"\b", re.IGNORECASE)
    return assistant


def test_wake_regex_does_not_match_hey_inside_they():
    assistant = _bare_assistant("hey")
    assert assistant._wake_re.search("I think they are wrong") is None


def test_wake_regex_does_not_match_hey_inside_obey_or_whey():
    assistant = _bare_assistant("hey")
    assert assistant._wake_re.search("you must obey the rules") is None
    assert assistant._wake_re.search("protein whey powder") is None


def test_wake_regex_matches_a_standalone_hey():
    assistant = _bare_assistant("hey")
    assert assistant._wake_re.search("hey what time is it") is not None
    assert assistant._wake_re.search("quick question, hey can you help") is not None


def test_wake_regex_is_case_insensitive():
    assistant = _bare_assistant("hey")
    assert assistant._wake_re.search("HEY open spotify") is not None


def test_strip_wake_returns_original_text_when_wake_is_only_a_substring():
    assistant = _bare_assistant("hey")
    assert assistant._strip_wake("they said hello") == "they said hello"


def test_strip_wake_strips_a_standalone_wake_word():
    assistant = _bare_assistant("hey")
    assert assistant._strip_wake("hey open spotify") == "open spotify"


def test_strip_wake_finds_the_wake_word_mid_sentence():
    assistant = _bare_assistant("hey")
    assert assistant._strip_wake("quick one, hey turn off the lights") == "turn off the lights"


def test_a_longer_wake_word_like_baymax_is_unaffected():
    assistant = _bare_assistant("baymax")
    assert assistant._wake_re.search("baymax open spotify") is not None
    assert assistant._wake_re.search("the baymaxx typo") is None
