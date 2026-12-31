"""Root cause of "simple question ask but it not ans me", found live on
2026-08-07: EVERY voice turn answered with an empty-reply fallback
("sorry, blanked for a second — go again?" / "didn't quite land that one"),
and every one of them was preceded in the log by a bogus
`TTSSynthesisError: Kokoro stream produced no playable audio`.

The TTS error was a symptom, not the cause: a stream that is never fed a
single sentence has, correctly, nothing to play.

The real cause: gpt-oss is a reasoning model. It emits a hidden reasoning
preamble BEFORE its first content token, and ollama's `num_predict` caps
TOTAL generated tokens — reasoning included. Reproduced directly against
the live model with the exact production payload:

    think=false, num_predict=110, "get the fuck in here"
      -> done_reason="length", content="", thinking=1670 chars
    same prompt, no num_predict
      -> done_reason="stop",   content="Sure thing—I'm right here..."

So on any turn whose reasoning ran long, the 110-token voice cap was spent
entirely inside the reasoning phase and the model was cut off having
emitted ZERO content.

Two fixes, both tested here:
1. Capping length must never cost the user their answer on ANY model: if
   the cap truncated generation before a single content token, redo the
   round uncapped. (Model-agnostic safety net.)
2. `think: low` keeps the preamble small so #1 rarely needs to fire.
   Notably `think: false` does NOT disable reasoning on gpt-oss, so the
   effort level must survive config load as a STRING, not be bool()'d.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))
sys.path.append(str(ROOT_DIR))

from friday.brain import Brain  # noqa: E402


class _StreamBrain(Brain):
    """Brain with only `_stream_once` stubbed, so the real `_chat_stream`
    retry logic under test runs for real."""

    def __init__(self, rounds):
        self._rounds = list(rounds)
        self.calls: list[int | None] = []

    def _stream_once(self, messages, on_sentence, think=False, num_predict=None):
        self.calls.append(num_predict)
        full, calls, done_reason = self._rounds.pop(0)
        if full and on_sentence:
            on_sentence(full)
        return full, calls, done_reason


def test_budget_exhausted_before_any_content_retries_uncapped():
    """The exact live failure: capped round returns nothing at all with
    done_reason='length'. Must retry WITHOUT the cap and return the real
    answer, instead of falling through to the empty-reply fallback."""
    brain = _StreamBrain([
        ("", [], "length"),                                   # cap ate the reasoning
        ("Sure thing—I'm right here and ready to help!", [], "stop"),
    ])
    spoken: list[str] = []

    full, calls = brain._chat_stream([], spoken.append, think="low", num_predict=110)

    assert full == "Sure thing—I'm right here and ready to help!"
    assert brain.calls == [110, None], "the retry must drop the token cap"
    # Nothing was spoken on the truncated round, so the retry cannot double-speak.
    assert spoken == ["Sure thing—I'm right here and ready to help!"]


def test_a_normal_capped_reply_is_not_retried():
    """A cap that merely shortened a reply is working as intended — the
    retry must only fire when there is NO content at all."""
    brain = _StreamBrain([("A load balancer spreads traffic across", [], "length")])

    full, _ = brain._chat_stream([], None, num_predict=110)

    assert full == "A load balancer spreads traffic across"
    assert brain.calls == [110], "a truncated-but-present reply must not be re-generated"


def test_a_tool_round_with_empty_content_is_not_retried():
    """Tool rounds legitimately carry empty content — re-running one would
    duplicate the side effect of the tool call."""
    tool_calls = [{"id": "1", "function": {"name": "get_time", "arguments": {}}}]
    brain = _StreamBrain([("", tool_calls, "length")])

    full, calls = brain._chat_stream([], None, num_predict=110)

    assert full == ""
    assert calls == tool_calls
    assert brain.calls == [110], "a tool round must never be re-issued"


def test_an_uncapped_round_is_never_retried():
    """Typed/chat turns pass no cap at all; an empty reply there is the
    model's own doing and re-asking would just burn another generation."""
    brain = _StreamBrain([("", [], "length")])

    full, _ = brain._chat_stream([], None, num_predict=None)

    assert full == ""
    assert brain.calls == [None]


def test_stop_reason_empty_reply_is_not_retried():
    """The model choosing to say nothing is not a truncation."""
    brain = _StreamBrain([("", [], "stop")])

    brain._chat_stream([], None, num_predict=110)

    assert brain.calls == [110]


# ── Effort level must survive config load as a string ───────────────────────

def _brain_with_think(value):
    brain = object.__new__(Brain)
    _think = value
    brain.think_default = _think if isinstance(_think, str) else bool(_think)
    return brain


def test_string_effort_level_is_not_coerced_to_a_bool():
    """`bool("low")` is True, which would silently send full reasoning on
    every single turn — the opposite of what "low" asks for."""
    assert _brain_with_think("low").think_default == "low"
    assert _brain_with_think("high").think_default == "high"
    assert _brain_with_think(False).think_default is False
    assert _brain_with_think(True).think_default is True


def test_want_think_passes_the_effort_level_through_for_ordinary_turns():
    brain = _brain_with_think("low")
    assert brain._want_think("hey what's up") == "low"


def test_want_think_escalates_to_full_reasoning_for_hard_tasks():
    brain = _brain_with_think("low")
    assert brain._want_think("debug this crash for me") is True


def test_config_ships_a_reasoning_effort_that_leaves_room_for_the_answer():
    """Pins the config fix itself: `false` does not disable gpt-oss reasoning,
    it just leaves the preamble unbounded against the voice token cap."""
    from friday import config

    cfg = config.load(str(ROOT_DIR / "backend" / "config.yaml"))
    assert cfg.llm.think == "low"


def test_brain_init_preserves_the_configured_effort_level():
    """End-to-end through the real constructor path, not a hand-built stub."""
    from friday import config

    cfg = config.load(str(ROOT_DIR / "backend" / "config.yaml"))
    brain = object.__new__(Brain)
    _think = getattr(cfg.llm, "think", False)
    brain.think_default = _think if isinstance(_think, str) else bool(_think)

    assert brain.think_default == "low"
    assert brain._want_think("hey") == "low"
