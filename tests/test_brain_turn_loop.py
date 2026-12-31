"""Tests for the shared Brain turn loop.

`respond()` and `respond_streaming()` used to be two ~130-line copies of the
same tool loop, so a fix to one silently missed the other. They now share
`_turn_loop`; these tests exercise both through that single path.

Also pins the tool-error heuristic. It used to be a substring search for
"error"/"failed" anywhere in a tool's output, so a web search result mentioning
"common errors" counted as a tool failure and could abort the turn.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "backend"))

from friday.brain import Brain  # noqa: E402


# ── Error heuristic ────────────────────────────────────────────────────────

@pytest.mark.parametrize("text", [
    "Error: Tool 'open_url' requires confirmation.",
    "unknown tool: frobnicate",
    "tool run_shell failed: permission denied",
    "shell error: command not found",
    "command timed out after 240s",
    "could not open spotify: no such binary",
    "no such directory: /nope",
])
def test_tool_failures_are_detected(text):
    assert Brain._looks_like_tool_error(text)


@pytest.mark.parametrize("text", [
    # The regression: ordinary content that merely mentions errors/failures.
    'Top result: "The 10 most common errors in Python" — realpython.com',
    "the build failed last week but the fix landed on monday",
    "Log analysis complete: 0 errors, 0 failures.",
    "saved to friday-notes/2026-07-29_report.md",
    "opened https://youtube.com",
    "monday 29 july 2026, 10:52 am",
    "",
    None,
])
def test_ordinary_output_is_not_a_failure(text):
    assert not Brain._looks_like_tool_error(text)


# ── Shared loop, exercised through both public entry points ────────────────

class _StubBrain(Brain):
    """Brain with the network and background learning stubbed out."""

    def __init__(self, tools, rounds):
        self.host = "http://stub"
        self.model = "stub"
        self.temperature = 0.0
        self.num_ctx = 4096
        self.keep_alive = -1
        self.think_default = False
        self.tools = tools
        self.memory = None
        self.persona = None
        self.skills = None
        self.habits = None
        self.kernel = None
        self._kernel_context = None
        self.base_prompt = "you are BAYMAX."
        self._session_summary = ""
        import threading
        self._summ_lock = threading.Lock()
        self.messages = [{"role": "system", "content": "you are BAYMAX."}]
        self._turns = 0
        self.last_trace = []
        self._ephemeral = []
        self._cancelled = threading.Event()
        self.background_max_tokens = 1024
        self._rounds = list(rounds)
        self.learned = []

    def _chat(self, messages, think=False, num_predict=None):
        return self._rounds.pop(0) if self._rounds else {"role": "assistant", "content": "done"}

    def _chat_stream(self, messages, on_sentence, think=False, num_predict=None):
        msg = self._rounds.pop(0) if self._rounds else {"role": "assistant", "content": "done"}
        content = msg.get("content") or ""
        if content and on_sentence:
            on_sentence(content)
        return content, msg.get("tool_calls") or []

    def _learn_async(self, user_text, reply):
        self.learned.append((user_text, reply))


class _StubTools:
    def __init__(self, results=None, risk_levels=None):
        self.results = results or {}
        self.risk_levels = risk_levels or {}
        self.calls = []
        self.current_user_text = ""
        self.last_blocked_call = None

    def schemas(self):
        return [{"type": "function", "function": {"name": "get_time"}}]

    def get_risk_level(self, name):
        return self.risk_levels.get(name, "R0")

    def is_user_confirming(self, user_text: str) -> bool:
        from friday_core.kernel.policy import user_is_confirming
        return user_is_confirming(user_text)

    def call(self, name, args):
        self.calls.append((name, args))
        return self.results.get(name, "ok")


def _tool_round(name, args=None):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": "1", "function": {"name": name, "arguments": args or {}}}],
    }


@pytest.mark.parametrize("streaming", [False, True])
def test_plain_reply_returns_turn_output(streaming):
    tools = _StubTools()
    brain = _StubBrain(tools, [{"role": "assistant", "content": "all good boss"}])

    if streaming:
        out = brain.respond_streaming("how are you", lambda s: None)
    else:
        out = brain.respond("how are you")

    assert out.display_text == "all good boss"
    assert out.speech_text
    assert out.tool_events == []


@pytest.mark.parametrize("streaming", [False, True])
def test_tool_call_then_reply_records_the_event(streaming):
    tools = _StubTools({"get_time": "monday 10:52 am"})
    rounds = [_tool_round("get_time"), {"role": "assistant", "content": "it's 10:52"}]
    brain = _StubBrain(tools, rounds)

    if streaming:
        out = brain.respond_streaming("time?", lambda s: None)
    else:
        out = brain.respond("time?")

    assert [c[0] for c in tools.calls] == ["get_time"]
    assert len(out.tool_events) == 1
    assert out.tool_events[0].name == "get_time"
    assert out.display_text == "it's 10:52"


@pytest.mark.parametrize("streaming", [False, True])
def test_identical_repeated_tool_call_is_stopped(streaming):
    tools = _StubTools({"get_time": "10:52"})
    rounds = [_tool_round("get_time"), _tool_round("get_time"),
              {"role": "assistant", "content": "unreachable"}]
    brain = _StubBrain(tools, rounds)

    if streaming:
        brain.respond_streaming("time?", lambda s: None)
    else:
        brain.respond("time?")

    assert len(tools.calls) == 1, "the duplicate call should not have executed"


@pytest.mark.parametrize("streaming", [False, True])
def test_search_results_mentioning_errors_do_not_abort_the_turn(streaming):
    """The exact false positive the old substring heuristic produced."""
    noisy = 'Top hits: "common errors in python", "why builds failed"'
    tools = _StubTools({"web_search": noisy})
    rounds = [_tool_round("web_search", {"query": "python"}),
              _tool_round("web_search", {"query": "python errors"}),
              {"role": "assistant", "content": "here's what i found"}]
    brain = _StubBrain(tools, rounds)

    if streaming:
        out = brain.respond_streaming("search python", lambda s: None)
    else:
        out = brain.respond("search python")

    assert len(tools.calls) == 2, "an error-shaped search result aborted the turn"
    assert out.display_text == "here's what i found"


@pytest.mark.parametrize("streaming", [False, True])
def test_repeated_real_tool_errors_break_the_loop(streaming):
    tools = _StubTools({"open_url": "Error: blocked by policy"})
    rounds = [_tool_round("open_url", {"url": "a"}),
              _tool_round("open_url", {"url": "b"}),
              {"role": "assistant", "content": "unreachable"}]
    brain = _StubBrain(tools, rounds)

    if streaming:
        brain.respond_streaming("open stuff", lambda s: None)
    else:
        brain.respond("open stuff")

    assert len(tools.calls) == 2, "loop should stop after the error budget"


@pytest.mark.parametrize("streaming", [False, True])
def test_empty_reply_after_a_tool_still_says_something(streaming):
    """TTS must never be handed an empty string."""
    tools = _StubTools({"get_time": "10:52"})
    rounds = [_tool_round("get_time"), {"role": "assistant", "content": ""}]
    brain = _StubBrain(tools, rounds)

    if streaming:
        out = brain.respond_streaming("time?", lambda s: None)
    else:
        out = brain.respond("time?")

    assert out.speech_text.strip()
    assert out.display_text.strip()


def test_streaming_only_speaks_the_final_round():
    """Tool-round chatter must never reach TTS."""
    tools = _StubTools({"get_time": "10:52"})
    rounds = [
        {"role": "assistant", "content": "let me check",
         "tool_calls": [{"id": "1", "function": {"name": "get_time", "arguments": {}}}]},
        {"role": "assistant", "content": "it's 10:52"},
    ]
    brain = _StubBrain(tools, rounds)

    spoken = []
    brain.respond_streaming("time?", spoken.append)

    assert spoken == ["it's 10:52"], f"intermediate round leaked to TTS: {spoken}"


def test_voice_turns_are_capped_to_fewer_tool_rounds():
    tools = _StubTools({"get_time": "10:52"})
    rounds = [_tool_round("get_time", {"i": i}) for i in range(10)]
    rounds.append({"role": "assistant", "content": "done"})
    brain = _StubBrain(tools, rounds)

    brain.respond("time?", num_predict=110)   # num_predict set => voice turn
    assert len(tools.calls) <= Brain._VOICE_MAX_TOOL_ROUNDS


def test_both_entry_points_share_one_loop():
    """Guard the dedup itself — the two copies drifting was the original bug."""
    import inspect

    src = inspect.getsource(Brain)
    assert src.count("_turn_loop(user_text, generate") == 2, (
        "respond/respond_streaming should both delegate to _turn_loop"
    )
    # The duplicated inline machinery must be gone from both.
    assert src.count("Prevented repeated identical tool call") == 1
    assert src.count("Voice turn exceeded 20s total deadline") == 1
