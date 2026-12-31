from __future__ import annotations

import sys
from pathlib import Path

# Add backend and workspace root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))
sys.path.append(str(ROOT_DIR))

from friday_core.turn import TurnOutput, ToolEvent


def test_make_speech_safe_strips_thinking():
    raw = "<think>let me think... yes, checking weather.</think>the weather is sunny today."
    cleaned = TurnOutput.make_speech_safe(raw)
    assert cleaned == "the weather is sunny today."


def test_make_speech_safe_strips_tool_call_xml():
    raw = "<tool_call>run_shell({'command': 'ls'})</tool_call>here are the files."
    cleaned = TurnOutput.make_speech_safe(raw)
    assert cleaned == "here are the files."


def test_make_speech_safe_strips_fallback_json():
    raw = '{"tool": "run_shell", "args": {"command": "ls"}}ok, I listed the files.'
    cleaned = TurnOutput.make_speech_safe(raw)
    assert cleaned == "ok, I listed the files."


def test_make_speech_safe_strips_markdown_formatting():
    raw = "### System Status\n* **CPU**: 45%\n* **RAM**: 80%\n[Dashboard](http://localhost) is ready."
    cleaned = TurnOutput.make_speech_safe(raw)
    assert "System Status" in cleaned
    assert "CPU: 45%" in cleaned
    assert "RAM: 80%" in cleaned
    assert "Dashboard is ready." in cleaned
    assert "http://localhost" not in cleaned
    assert "###" not in cleaned
    assert "**" not in cleaned
    assert "*" not in cleaned


def test_make_display_safe_preserves_markdown():
    raw = "<think>hide this</think>### Heading\n* **bold item**\n[Link](http://test)"
    cleaned = TurnOutput.make_display_safe(raw)
    assert "### Heading" in cleaned
    assert "**bold item**" in cleaned
    assert "[Link](http://test)" in cleaned
    assert "<think>" not in cleaned
    assert "hide this" not in cleaned


def test_make_display_safe_strips_a_leading_emotion_tag():
    """Regression: a real live reply showed "[neutral] got it boss, what's
    up?" verbatim in the chat/log — the desktop voice loop strips this tag
    from each SPOKEN sentence individually (backend/friday/assistant.py's
    _parse_emotion), but that never touched the aggregate display_text
    TurnOutput carries, so the raw tag reached every other consumer."""
    cleaned = TurnOutput.make_display_safe("[neutral] got it boss, what's up?")
    assert cleaned == "got it boss, what's up?"


def test_make_display_safe_strips_emotion_tag_case_insensitively_with_parens():
    cleaned = TurnOutput.make_display_safe("(Happy) that went well!")
    assert cleaned == "that went well!"


def test_make_display_safe_does_not_strip_an_unrelated_bracketed_word():
    cleaned = TurnOutput.make_display_safe("[Link](http://test) still here")
    assert "[Link]" in cleaned


def test_turn_output_defaults():
    turn = TurnOutput(display_text="Hello", speech_text="Hello speech")
    assert turn.display_text == "Hello"
    assert turn.speech_text == "Hello speech"
    assert len(turn.tool_events) == 0
    assert turn.generation_id is not None
    assert not turn.interrupted


def test_make_display_safe_strips_an_emotion_tag_that_is_not_at_the_start():
    """The tag is SUPPOSED to lead the reply, but the model does not always
    put it there. Observed live:

        just a quick reply: [neutral] i'm friday - your on-call assistant

    A ^-anchored pattern matched nothing and the raw tag reached the chat
    bubble."""
    out = TurnOutput.make_display_safe(
        "just a quick reply: [neutral] i'm friday - your on-call assistant")

    assert "[neutral]" not in out
    assert "i'm friday" in out


def test_make_display_safe_strips_every_emotion_tag_in_a_reply():
    out = TurnOutput.make_display_safe("[calm] first part. [excited] second part.")

    assert "[calm]" not in out and "[excited]" not in out
    assert "first part." in out and "second part." in out


def test_make_display_safe_still_keeps_unrelated_bracketed_text_anywhere():
    """Only the closed set of emotion words is a tag; real bracketed prose
    must survive wherever it appears."""
    out = TurnOutput.make_display_safe("see the note [important] and [TODO] later")

    assert "[important]" in out
    assert "[TODO]" in out


def test_make_speech_safe_strips_emoji():
    """kokoro has no pronunciation for a pictograph — it comes out as silence
    or as a mangled noise mid-word. Live: she opened a quiz with
    "1️⃣ Q: in avengers doomsday..." and the keycap reached the engine, because
    the sanitizer handled the markdown around it and left the symbol."""
    from friday_core.turn import TurnOutput

    assert TurnOutput.make_speech_safe("1️⃣ Q: which species?") == "1 Q: which species?"
    assert TurnOutput.make_speech_safe("done ✅ build passed \U0001F389") == "done build passed"
    assert TurnOutput.make_speech_safe("shipped \U0001F680") == "shipped"


def test_make_speech_safe_keeps_ordinary_punctuation():
    """The emoji sweep must not eat dashes, quotes or maths."""
    from friday_core.turn import TurnOutput

    text = "she said — correctly — that 2 + 2 = 4, “obviously”."
    assert TurnOutput.make_speech_safe(text) == text
