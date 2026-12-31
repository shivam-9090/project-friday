"""STT mis-hears the wake word, and that used to cost her the whole turn.

Live, "friday" came back from whisper as "freddy". Two separate failures
followed from that one mis-transcription:

  1. The utterance did not match the wake word, so it was silently DROPPED —
     she simply never answered.
  2. The wrong name travelled into the conversation the model reads, and it
     adopted it. Asked "what's your name?", she answered "my name is freddy".
     (A learned rule in soul.md reinforced it — removed separately.)

So aliases must both WAKE her and be NORMALIZED out of the transcript before
anything else — the ignore filter, the logs, or the model — ever sees them.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "backend"))

from friday.assistant import Baymax  # noqa: E402


def _wake(wake="friday", aliases=("freddy", "fridays", "friyay", "fry day")):
    b = object.__new__(Baymax)
    b.wake = wake
    b.wake_aliases = [a.lower() for a in aliases]
    variants = sorted({b.wake, *b.wake_aliases}, key=len, reverse=True)
    b._wake_re = re.compile(
        r"\b(?:" + "|".join(re.escape(v) for v in variants) + r")\b", re.IGNORECASE)
    return b


# ── waking ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("heard", [
    "friday what time is it",
    "freddy what time is it",          # the exact live mis-transcription
    "Freddy, what time is it?",
    "fridays what time is it",
    "fry day what time is it",
])
def test_a_misheard_wake_word_still_wakes_her(heard):
    assert _wake()._wake_re.search(heard), f"{heard!r} was dropped entirely"


@pytest.mark.parametrize("heard", [
    "what time is it",
    "i had a fried egg",               # contains 'fri' but is not the wake word
    "my friend called",
    "the fridge is empty",
])
def test_ordinary_speech_does_not_false_wake(heard):
    assert not _wake()._wake_re.search(heard)


def test_the_full_alias_phrase_is_stripped_not_just_part_of_it():
    """Longest-first alternation matters: a partial strip would leave "day"
    glued to the front of the command."""
    b = _wake()
    assert b._strip_wake("fry day what time is it") == "what time is it"


@pytest.mark.parametrize("heard,expected", [
    ("friday, open youtube", "open youtube"),
    ("freddy, open youtube", "open youtube"),
    ("Freddy open youtube", "open youtube"),
])
def test_the_command_survives_stripping_either_form(heard, expected):
    assert _wake()._strip_wake(heard) == expected


# ── normalizing the wrong name out of the transcript ────────────────────────

@pytest.mark.parametrize("heard,expected", [
    ("freddy what time is it", "friday what time is it"),
    ("hey freddy", "hey friday"),
    ("Freddy, are you there?", "friday, are you there?"),
    ("thanks freddy", "thanks friday"),
])
def test_the_wrong_name_never_reaches_the_model(heard, expected):
    """This is what stopped her introducing herself as "freddy"."""
    assert _wake()._normalize_wake(heard).lower() == expected


def test_normalizing_leaves_an_already_correct_transcript_alone():
    b = _wake()
    assert b._normalize_wake("friday what time is it") == "friday what time is it"


def test_normalizing_does_not_touch_unrelated_words():
    b = _wake()
    assert b._normalize_wake("my friend fred called") == "my friend fred called"


def test_normalizing_is_safe_with_no_aliases_configured():
    b = _wake(aliases=())
    assert b._normalize_wake("freddy what time is it") == "freddy what time is it"


def test_normalizing_handles_empty_text():
    assert _wake()._normalize_wake("") == ""


# ── the real configured values ──────────────────────────────────────────────

def test_the_shipped_config_actually_wires_this_up():
    from friday import config

    cfg = config.load(str(ROOT / "backend" / "config.yaml"))
    b = object.__new__(Baymax)
    b.cfg = cfg
    b.wake = cfg.wake_word.lower()
    b.wake_aliases = [str(a).lower() for a in (getattr(cfg, "wake_aliases", None) or [])]
    variants = sorted({b.wake, *b.wake_aliases}, key=len, reverse=True)
    b._wake_re = re.compile(
        r"\b(?:" + "|".join(re.escape(v) for v in variants) + r")\b", re.IGNORECASE)

    assert b._wake_re.search("freddy what time is it")
    assert b._normalize_wake("freddy what time is it") == "friday what time is it"


def test_the_stt_bias_prompt_biases_toward_the_wake_word():
    """initial_prompt is strongest for vocabulary it actually contains, so the
    wake word has to be in it — biasing toward "baymax" while the wake word
    was "friday" is what left the mis-transcription unopposed."""
    from friday import config

    cfg = config.load(str(ROOT / "backend" / "config.yaml"))
    assert cfg.wake_word.lower() in cfg.stt.prompt.lower()
