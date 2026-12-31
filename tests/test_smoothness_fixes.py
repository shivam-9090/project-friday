"""Follow-up smoothness/latency fixes:

1. silence_seconds tuned 1.0 -> 0.7 (snappier turn-taking, per request).
2. The empty-reply fallback ("Done." / "I completed that task.") was a fixed
   robotic string every single time — varied, warmer phrasing now, matching
   the persona's own stated voice (soul.md: warm, human, never templated).
3. ToolRegistry.call()'s audit-log write was synchronous file I/O on the
   calling thread for EVERY tool call, including trivial R0 reads, plus an
   os.makedirs() stat repeated on every call. Moved off the hot path.
"""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))
sys.path.append(str(ROOT_DIR))


# ── silence_seconds ─────────────────────────────────────────────────────────

def test_silence_seconds_tuned_down():
    """Dead air on EVERY turn — measured as the largest fixed cost in the
    1.7-2.1s gap between the user finishing and her first word. 1.0 -> 0.7 ->
    0.45, kept safe by the silero VAD knowing speech from noise."""
    from friday import config

    cfg = config.load(str(ROOT_DIR / "backend" / "config.yaml"))
    assert float(cfg.audio.silence_seconds) == pytest.approx(0.45)


# ── Varied, warmer fallback replies ──────────────────────────────────────────

def test_fallback_pools_no_longer_contain_the_old_robotic_strings():
    from friday.brain import _EMPTY_REPLY_FALLBACKS, _TOOL_DONE_FALLBACKS

    all_phrases = _TOOL_DONE_FALLBACKS + _EMPTY_REPLY_FALLBACKS
    assert "Done." not in all_phrases
    assert "I completed that task." not in all_phrases
    assert len(_TOOL_DONE_FALLBACKS) > 1, "a single fixed phrase is the exact bug being fixed"
    assert len(_EMPTY_REPLY_FALLBACKS) > 1


def test_fallback_used_when_tool_events_present_comes_from_the_tool_done_pool():
    from friday.brain import _TOOL_DONE_FALLBACKS
    from test_brain_turn_loop import _StubBrain, _StubTools, _tool_round

    tools = _StubTools({"get_time": "monday 10:52 am"})
    rounds = [_tool_round("get_time"), {"role": "assistant", "content": ""}]
    brain = _StubBrain(tools, rounds)

    out = brain.respond("what time is it")

    assert out.speech_text in _TOOL_DONE_FALLBACKS


def test_a_blocked_confirmation_required_tool_never_claims_success():
    """Regression, found live: a tool call blocked pending verbal
    confirmation (R2/R3 policy) returns 'Error: ...REQUIRES_CONFIRMATION:
    <id>'. When the model's own follow-up reply came back empty, the old
    fallback logic only checked "were any tools called at all" — so a
    BLOCKED action (nothing happened) got a _TOOL_DONE_FALLBACKS phrase
    like "there you go." / "all set.", falsely telling the user the action
    succeeded. Must use the honest confirmation-needed pool instead."""
    from friday.brain import _CONFIRMATION_FALLBACKS, _TOOL_DONE_FALLBACKS
    from test_brain_turn_loop import _StubBrain, _StubTools, _tool_round

    tools = _StubTools({
        "open_url": "Error: Tool 'open_url' is a medium-risk action that requires "
                    "verbal confirmation. REQUIRES_CONFIRMATION:ab6dfb39-6139-4511-adf6-db4f6dae697b",
    })
    rounds = [_tool_round("open_url", {"url": "https://youtube.com"}), {"role": "assistant", "content": ""}]
    brain = _StubBrain(tools, rounds)

    out = brain.respond("can you open youtube for me?")

    assert out.speech_text in _CONFIRMATION_FALLBACKS
    assert out.speech_text not in _TOOL_DONE_FALLBACKS


def test_a_plain_yes_deterministically_retries_a_blocked_tool_call():
    """Reproduces the exact live failure: BAYMAX blocked open_url pending
    confirmation ("that needs your go-ahead first — should I proceed?"),
    the user said "yes, do it.", and the model's very next reply came back
    completely empty — no tool_calls at all — because it never actually
    re-invoked open_url. Nothing ever happened; the user just got a
    generic "didn't quite land that one" as if they'd mumbled.

    The retry must not depend on the model choosing to re-call the tool:
    it has to happen deterministically, purely from (a) a tool being left
    blocked last turn and (b) this turn's text reading as an affirmative."""
    from friday_core.turn import TurnOutput
    from test_brain_turn_loop import _StubBrain, _StubTools

    tools = _StubTools(
        results={"open_url": "opened https://youtube.com"},
        risk_levels={"open_url": "R2"},
    )
    brain = _StubBrain(tools, [])

    # Turn 1: model calls open_url, ToolRegistry blocks it (simulated the
    # same way the real ToolRegistry.call() does: sets last_blocked_call
    # and returns the REQUIRES_CONFIRMATION error as the tool result).
    tools.last_blocked_call = {"name": "open_url", "args": {"url": "https://youtube.com"}}
    tools.results["open_url"] = (
        "Error: Tool 'open_url' is a medium-risk action that requires verbal "
        "confirmation. REQUIRES_CONFIRMATION:abc-123"
    )

    # Turn 2: the user just says yes — the model, exactly like the live
    # failure, produces an empty reply with NO tool_calls at all.
    tools.results["open_url"] = "opened https://youtube.com"  # what a REAL retry would return
    brain._rounds = [{"role": "assistant", "content": ""}]
    out = brain.respond("yes, do it.")

    assert isinstance(out, TurnOutput)
    assert ("open_url", {"url": "https://youtube.com"}) in tools.calls
    assert tools.last_blocked_call is None  # consumed, doesn't leak into the next turn
    assert any(e.name == "open_url" and "opened" in e.result for e in out.tool_events)
    # The real retry succeeded, so this must NOT read as a confirmation-needed
    # or error fallback — it earns the ordinary "done" pool.
    from friday.brain import _TOOL_DONE_FALLBACKS
    assert out.speech_text in _TOOL_DONE_FALLBACKS


def test_a_non_affirmative_reply_does_not_trigger_the_retry():
    from test_brain_turn_loop import _StubBrain, _StubTools

    tools = _StubTools(risk_levels={"open_url": "R2"})
    tools.last_blocked_call = {"name": "open_url", "args": {"url": "https://youtube.com"}}
    brain = _StubBrain(tools, [{"role": "assistant", "content": "no worries, never mind then"}])

    brain.respond("actually never mind")

    assert tools.calls == []
    assert tools.last_blocked_call is not None  # still pending — nothing confirmed it


def test_a_genuinely_failed_tool_does_not_claim_success_either():
    from friday.brain import _TOOL_DONE_FALLBACKS, _TOOL_ERROR_FALLBACKS
    from test_brain_turn_loop import _StubBrain, _StubTools, _tool_round

    tools = _StubTools({"open_app": "Error: could not find app 'spotify'"})
    rounds = [_tool_round("open_app", {"name": "spotify"}), {"role": "assistant", "content": ""}]
    brain = _StubBrain(tools, rounds)

    out = brain.respond("open spotify")

    assert out.speech_text in _TOOL_ERROR_FALLBACKS
    assert out.speech_text not in _TOOL_DONE_FALLBACKS


# ── Non-blocking audit log ───────────────────────────────────────────────────

def test_audit_write_does_not_block_the_calling_thread(tmp_path, monkeypatch):
    """call() must return before the audit file necessarily exists — the write
    happens on a background thread."""
    from friday.tools import ToolRegistry

    cfg = MagicMock()
    cfg._root = str(tmp_path / "backend")
    cfg.tools.sandbox_dir = str(tmp_path / "sandbox")
    registry = ToolRegistry(cfg)

    slow_write_started = []

    def slow_write(record):
        slow_write_started.append(time.monotonic())
        time.sleep(0.2)
        log_dir = tmp_path / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / "audit.jsonl").write_text(json.dumps(record) + "\n")

    monkeypatch.setattr(registry, "_write_audit_record", slow_write)

    registry._tools["noop"] = (
        {"function": {"name": "noop"}}, lambda: "ok"
    )

    t0 = time.monotonic()
    result = registry.call("noop", {})
    elapsed = time.monotonic() - t0

    assert result == "ok"
    assert elapsed < 0.1, (
        f"call() took {elapsed:.3f}s — the audit write is blocking the caller again"
    )

    # Give the background thread time to actually run and confirm it did.
    time.sleep(0.4)
    assert slow_write_started, "the audit writer was never invoked"


def test_audit_record_eventually_lands_on_disk(tmp_path):
    from friday.tools import ToolRegistry

    cfg = MagicMock()
    cfg._root = str(tmp_path / "backend")
    cfg.tools.sandbox_dir = str(tmp_path / "sandbox")
    registry = ToolRegistry(cfg)
    registry._tools["noop"] = ({"function": {"name": "noop"}}, lambda: "ok")

    registry.call("noop", {"x": 1})

    audit_path = tmp_path / "logs" / "audit.jsonl"
    for _ in range(50):
        if audit_path.exists() and audit_path.read_text().strip():
            break
        time.sleep(0.05)

    assert audit_path.exists(), "audit.jsonl was never created"
    record = json.loads(audit_path.read_text().strip().splitlines()[-1])
    assert record["tool"] == "noop"
    assert record["arguments"] == {"x": 1}


def test_audit_directory_check_is_cached_across_calls(tmp_path):
    """os.makedirs() used to run on EVERY call; verify it's only resolved once."""
    from friday.tools import ToolRegistry

    cfg = MagicMock()
    cfg._root = str(tmp_path / "backend")
    cfg.tools.sandbox_dir = str(tmp_path / "sandbox")
    registry = ToolRegistry(cfg)
    registry._tools["noop"] = ({"function": {"name": "noop"}}, lambda: "ok")

    assert registry._audit_dir_ready is False
    registry.call("noop", {})
    time.sleep(0.3)
    assert registry._audit_dir_ready is True
    cached_path = registry._audit_log_path

    registry.call("noop", {})
    time.sleep(0.3)
    assert registry._audit_log_path == cached_path
