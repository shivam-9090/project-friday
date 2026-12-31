"""Launching something the user just asked for must not need confirmation.

R2 means "ask the user out loud, every single time". That is right for a
phone call or a text — real-world side effects reaching other people. It was
also applied to open_app / open_url / youtube_play, which meant every launch
was blocked. Live:

  [heard] thank you. can you start the song?
  [tool]  open_app({"name": "spotify"}) -> Error: ... REQUIRES_CONFIRMATION:...
  [reply] what's on your plate today, boss?

Nothing ever launched — reported as "none of the tools work" — and the
blocked call's error string left the model answering with a non-sequitur
instead of asking for the go-ahead.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "backend"))

from friday.tools import ToolRegistry  # noqa: E402


def _registry(tmp_path):
    cfg = MagicMock()
    cfg._root = str(tmp_path / "backend")
    cfg.tools.sandbox_dir = str(tmp_path / "sandbox")
    return ToolRegistry(cfg)


@pytest.mark.parametrize("tool", [
    "open_app", "open_url", "youtube_play", "phone_open_app", "phone_open_url",
])
def test_launches_do_not_require_confirmation(tmp_path, tool):
    """Local/phone launches are visible, reversible and explicitly requested."""
    assert _registry(tmp_path).get_risk_level(tool) == "R1"


@pytest.mark.parametrize("tool", ["phone_call", "phone_text"])
def test_actions_that_reach_other_people_stay_gated(tmp_path, tool):
    """The gate must not be thrown out wholesale — these are the calls it
    actually exists for."""
    assert _registry(tmp_path).get_risk_level(tool) == "R2"


@pytest.mark.parametrize("tool", ["run_shell", "phone_uninstall"])
def test_destructive_tools_stay_at_the_highest_risk(tmp_path, tool):
    assert _registry(tmp_path).get_risk_level(tool) == "R3"


def test_launches_are_still_audited_not_silently_unrestricted(tmp_path):
    """R1, not R0 — the action is still recorded, it just isn't interrogated."""
    reg = _registry(tmp_path)
    assert reg.get_risk_level("open_app") != "R0"
    assert reg.get_risk_level("get_time") == "R0"


def test_the_spotify_call_that_was_blocked_live_now_goes_through(tmp_path):
    """End-to-end intent: the exact live call must no longer come back as a
    confirmation error."""
    reg = _registry(tmp_path)
    reg._tools["open_app"] = ({"function": {"name": "open_app"}},
                              lambda name=None: f"opened {name}.")
    reg.current_user_text = "thank you. can you start the song?"

    result = reg.call("open_app", {"name": "spotify"})

    assert "REQUIRES_CONFIRMATION" not in result
    assert result == "opened spotify."


# ── a genuinely gated tool must ASK ─────────────────────────────────────────

def test_a_blocked_tool_forces_an_actual_question(tmp_path):
    """The model answered "what's on your plate today, boss?" to a blocked
    call. The user is never asked, so nothing can ever proceed."""
    from friday.brain import _CONFIRMATION_FALLBACKS
    from test_brain_turn_loop import _StubBrain, _StubTools, _tool_round

    tools = _StubTools({"phone_text": "Error: requires verbal confirmation. "
                                      "REQUIRES_CONFIRMATION:abc-123"})
    rounds = [_tool_round("phone_text", {"to": "mum", "body": "hi"}),
              {"role": "assistant", "content": "what's on your plate today, boss?"}]
    brain = _StubBrain(tools, rounds)

    out = brain.respond("text mum hi")

    assert out.speech_text in _CONFIRMATION_FALLBACKS
    assert "?" in out.speech_text
    assert out.display_text == out.speech_text


def test_a_model_that_already_asks_properly_is_left_alone(tmp_path):
    """Don't clobber a good, specific question with a generic one."""
    from test_brain_turn_loop import _StubBrain, _StubTools, _tool_round

    good = "i'm about to text mum “hi”. should i go ahead?"
    tools = _StubTools({"phone_text": "Error: REQUIRES_CONFIRMATION:abc-123"})
    rounds = [_tool_round("phone_text", {"to": "mum"}),
              {"role": "assistant", "content": good}]
    brain = _StubBrain(tools, rounds)

    assert brain.respond("text mum hi").speech_text == good


def test_a_successful_tool_reply_is_never_turned_into_a_question(tmp_path):
    from test_brain_turn_loop import _StubBrain, _StubTools, _tool_round

    tools = _StubTools({"open_app": "opened spotify."})
    rounds = [_tool_round("open_app", {"name": "spotify"}),
              {"role": "assistant", "content": "spotify's up, boss."}]
    brain = _StubBrain(tools, rounds)

    assert brain.respond("start the song").speech_text == "spotify's up, boss."


@pytest.mark.parametrize("reply", [
    "what's on your plate today, boss?",   # the exact live non-sequitur
    "sure thing!",
    "anything else?",
    "how's your day going?",
])
def test_a_reply_that_does_not_ask_to_proceed_is_replaced(reply):
    """Ending in "?" is not the same as asking for the go-ahead."""
    from friday.brain import _CONFIRMATION_FALLBACKS
    from test_brain_turn_loop import _StubBrain, _StubTools, _tool_round

    tools = _StubTools({"phone_text": "Error: REQUIRES_CONFIRMATION:abc-123"})
    brain = _StubBrain(tools, [_tool_round("phone_text", {"to": "mum"}),
                               {"role": "assistant", "content": reply}])

    assert brain.respond("text mum hi").speech_text in _CONFIRMATION_FALLBACKS


@pytest.mark.parametrize("reply", [
    "i'm about to text mum. should i go ahead?",
    "want me to send that?",
    "shall i proceed?",
    "i need to text mum — may i?",
])
def test_a_reply_that_does_ask_is_preserved(reply):
    from test_brain_turn_loop import _StubBrain, _StubTools, _tool_round

    tools = _StubTools({"phone_text": "Error: REQUIRES_CONFIRMATION:abc-123"})
    brain = _StubBrain(tools, [_tool_round("phone_text", {"to": "mum"}),
                               {"role": "assistant", "content": reply}])

    assert brain.respond("text mum hi").speech_text == reply
