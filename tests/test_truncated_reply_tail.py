"""A capped reply must not trail off mid-word.

voice_max_tokens caps TOTAL generated tokens, so a long answer simply stops
wherever the budget ran out. Live:

  [reply] i help you get work done—run code, set up projects, launch apps,
          control your phone, manage tasks and reminders, pull docs from
          context7, play music or lofi, keep track of goals and daily

"goals and daily" is where the budget ended. Spoken aloud that trails off
into nothing, which is what "after a long answer it says nothing" described.

Only trimmed when generation actually hit the cap AND there is a complete
sentence to fall back to — a short reply with no punctuation must never be
emptied out.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "backend"))

from friday.brain import Brain  # noqa: E402


def test_the_live_truncated_reply_loses_only_its_broken_tail():
    text = ("i help you get work done. i can run code, set up projects and launch "
            "apps. i also keep track of goals and daily")

    out = Brain._drop_truncated_tail(text)

    assert out.endswith("launch apps.")
    assert "goals and daily" not in out


def test_a_complete_reply_is_untouched():
    text = "spotify is up, boss. anything else?"
    assert Brain._drop_truncated_tail(text) == text


def test_a_short_reply_with_no_punctuation_is_never_emptied():
    """There is no complete sentence to fall back to — keep what we have."""
    assert Brain._drop_truncated_tail("opening youtube") == "opening youtube"


def test_a_substantial_unpunctuated_tail_is_kept_rather_than_discarded():
    """A long trailing clause is real content, not a cut-off fragment; losing
    it silently would be worse than the trailing-off it fixes."""
    tail = " ".join(f"word{i}" for i in range(30))
    text = f"here is the first part. {tail}"

    assert Brain._drop_truncated_tail(text) == text


def test_empty_text_is_safe():
    assert Brain._drop_truncated_tail("") == ""
    assert Brain._drop_truncated_tail(None) is None


def test_question_and_exclamation_endings_count_as_complete():
    assert Brain._drop_truncated_tail("all set! and then we") == "all set!"
    assert Brain._drop_truncated_tail("ready? next we can") == "ready?"


# ── wired into the turn only when the cap actually truncated ────────────────

def _brain_with(content, truncated):
    from test_brain_turn_loop import _StubBrain, _StubTools

    brain = _StubBrain(_StubTools(), [{"role": "assistant", "content": content}])
    brain._last_truncated = truncated
    return brain


def test_a_truncated_turn_drops_the_broken_tail():
    long_reply = "i can run code. i can launch apps. i keep track of goals and daily"
    out = _brain_with(long_reply, truncated=True).respond("what can you do")

    assert "goals and daily" not in out.display_text
    assert out.display_text.endswith("launch apps.")


def test_an_untruncated_turn_keeps_everything():
    """The model choosing to end without final punctuation is not truncation."""
    reply = "i can run code. i keep track of goals and daily"
    out = _brain_with(reply, truncated=False).respond("what can you do")

    assert "goals and daily" in out.display_text


def test_the_spoken_text_is_trimmed_too_not_just_the_screen():
    long_reply = "i can run code. i can launch apps. i keep track of goals and daily"
    out = _brain_with(long_reply, truncated=True).respond("what can you do")

    assert "goals and daily" not in out.speech_text
    assert out.speech_text.strip()
