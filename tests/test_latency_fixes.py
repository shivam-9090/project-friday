"""Latency-focused fixes to the real-time voice pipeline.

Each test pins one specific "small thing" found during a latency audit —
either a hardcoded slow path, or per-tool-call overhead on the hottest,
most-frequently-called class of tool (R0 reads).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))
sys.path.append(str(ROOT_DIR))


# ── TTS streaming was hardcoded off regardless of config ───────────────────

def test_stream_speech_defaults_to_true_in_shipped_config():
    from friday import config

    cfg = config.load(str(ROOT_DIR / "backend" / "config.yaml"))
    assert bool(getattr(cfg.llm, "stream_speech", False)) is True


def test_assistant_stream_ok_honors_config_not_hardcoded():
    """_stream_ok() used to `return False` unconditionally — streaming
    machinery (Brain.respond_streaming, _stream_speak, the pipelined TTS
    workers) existed and was tested, but nothing in the desktop voice loop
    ever reached it. This is the single biggest lever for perceived
    responsiveness: streaming starts playing audio within ~1s of the model's
    first sentence instead of waiting for the whole reply AND the whole
    synthesis to finish first.
    """
    src = (ROOT_DIR / "backend" / "friday" / "assistant.py").read_text(encoding="utf-8")
    stream_ok_body = src.split("def _stream_ok(self)", 1)[1].split("\n\n", 1)[0]
    assert "return False" not in stream_ok_body
    assert "stream_speech" in stream_ok_body


def test_assistant_stream_ok_reflects_live_config_value():
    from friday.assistant import Baymax

    fake = Baymax.__new__(Baymax)  # skip __init__, only exercise _stream_ok
    fake.cfg = MagicMock()
    fake.cfg.llm.stream_speech = True
    assert fake._stream_ok() is True

    fake.cfg.llm.stream_speech = False
    assert fake._stream_ok() is False


# ── ModeManager.get_mode() was an unconditional Redis round-trip ───────────

class _FakeAsyncRedis:
    """Counts real get() calls so the test can prove the cache is working."""

    def __init__(self, value: bytes | None = b"LOCAL"):
        self.value = value
        self.get_calls = 0
        self.set_calls = 0

    async def get(self, key):
        self.get_calls += 1
        return self.value

    async def set(self, key, value):
        self.set_calls += 1
        self.value = value.encode() if isinstance(value, str) else value

    async def publish(self, channel, message):
        pass


def test_get_mode_is_cached_within_the_ttl_window():
    from friday_core.kernel.modes import ModeManager, OperatingMode

    redis = _FakeAsyncRedis(b"LOCAL")
    mgr = ModeManager(redis_pool=redis)
    mgr._cache_ttl = 5.0   # generous window so timing jitter can't flake this

    for _ in range(20):
        assert mgr.get_mode() == OperatingMode.LOCAL

    assert redis.get_calls == 1, (
        f"expected exactly one Redis round-trip for 20 calls within the TTL, "
        f"got {redis.get_calls} — the per-tool-call cache regressed"
    )


def test_get_mode_refreshes_after_ttl_expires():
    from friday_core.kernel.modes import ModeManager, OperatingMode

    redis = _FakeAsyncRedis(b"LOCAL")
    mgr = ModeManager(redis_pool=redis)
    mgr._cache_ttl = 0.05

    assert mgr.get_mode() == OperatingMode.LOCAL
    time.sleep(0.08)
    redis.value = b"AWAY"
    assert mgr.get_mode() == OperatingMode.AWAY
    assert redis.get_calls == 2


def test_set_mode_updates_the_cache_immediately_no_stale_read():
    """A mode change made by this process must be visible on the very next
    get_mode() call, not delayed by the cache TTL — otherwise 'lock the
    house down' would be a multi-second no-op from the caller's own
    perspective."""
    from friday_core.kernel.modes import ModeManager, OperatingMode

    redis = _FakeAsyncRedis(b"LOCAL")
    mgr = ModeManager(redis_pool=redis)
    mgr._cache_ttl = 10.0   # would mask a stale-cache bug if set_mode didn't update it

    assert mgr.get_mode() == OperatingMode.LOCAL
    mgr.set_mode(OperatingMode.LOCKED)
    assert mgr.get_mode() == OperatingMode.LOCKED
    # No extra Redis GET was needed to see the new value.
    assert redis.get_calls == 1


def test_emergency_mode_change_by_another_process_is_seen_within_the_ttl():
    """The cache only affects how fast a mode change from ANOTHER process is
    picked up for gating NEW tool calls — not how fast in-flight work is
    killed (that's the separate friday:emergency_cancel pub/sub listener,
    unaffected by this cache). Bound the staleness window explicitly."""
    from friday_core.kernel.modes import ModeManager, OperatingMode

    redis = _FakeAsyncRedis(b"LOCAL")
    mgr = ModeManager(redis_pool=redis)
    mgr._cache_ttl = 0.05

    assert mgr.get_mode() == OperatingMode.LOCAL
    redis.value = b"EMERGENCY"   # another process flipped it
    time.sleep(0.08)
    assert mgr.get_mode() == OperatingMode.EMERGENCY


def test_get_mode_handles_a_decode_responses_true_redis_client():
    """redis_pool is caller-injected (ExecutionKernel(redis_pool=...)); every
    real call site today passes the arq pool (bytes), but nothing stops a
    future caller from injecting a decode_responses=True client (str) — e.g.
    the plain redis.Redis(..., decode_responses=True) pattern already used
    elsewhere in this codebase (assistant.py's scheduler, phone.py). A
    hardcoded val.decode() would raise AttributeError on a str value; that
    got silently swallowed by get_mode()'s outer except and FAILED OPEN to
    the default LOCAL mode — the wrong direction for a manager that also
    gates LOCKED/EMERGENCY. Must read the real mode regardless of which
    representation the client returns."""
    from friday_core.kernel.modes import ModeManager, OperatingMode

    redis = _FakeAsyncRedis("LOCKED")  # str, not bytes
    mgr = ModeManager(redis_pool=redis)

    assert mgr.get_mode() == OperatingMode.LOCKED


# ── R0 tool calls used to pay 2-3 synchronous Postgres round-trips ─────────

def test_step_executor_skips_db_when_record_to_db_is_false():
    from friday_core.kernel.executor import StepExecutor
    from friday_core.kernel.models import ExecutionStep

    adapter = MagicMock()
    adapter.call.return_value = "12:34pm"
    executor = StepExecutor(adapter=adapter, run_id="run1", record_to_db=False)

    calls = []
    executor._record_step = lambda *a, **kw: calls.append("record_step")
    executor._check_idempotency = lambda *a, **kw: calls.append("check_idempotency") or None

    step = ExecutionStep(tool="get_time", arguments={}, risk="R0", idempotency_key="k1")
    result = executor.execute_sync(step)

    assert result == "12:34pm"
    assert calls == [], f"DB helpers were called despite record_to_db=False: {calls}"


def test_step_executor_still_records_by_default():
    """Default behaviour (every existing call site) must be unchanged."""
    from friday_core.kernel.executor import StepExecutor
    from friday_core.kernel.models import ExecutionStep

    adapter = MagicMock()
    adapter.call.return_value = "ok"
    executor = StepExecutor(adapter=adapter, run_id="run1")  # record_to_db not passed

    calls = []
    executor._record_step = lambda *a, **kw: calls.append("record_step")

    step = ExecutionStep(tool="take_note", arguments={"text": "x"}, risk="R1")
    executor.execute_sync(step)

    assert calls == ["record_step"]


def _tool_schema(name: str, args: list[str] | None = None, required: list[str] | None = None) -> dict:
    """Minimal OpenAI-function-style schema, matching what KernelRegistry /
    IntentCompiler expect from ToolRegistry.schemas() (see
    tests/kernel/test_turn_flow.py for the pattern this mirrors)."""
    args = args or []
    return {
        "function": {
            "name": name,
            "description": "",
            "parameters": {
                "type": "object",
                "properties": {a: {"type": "string"} for a in args},
                "required": required or [],
            },
        }
    }


def test_enforce_execute_skips_execution_run_bookkeeping_for_r0(monkeypatch):
    """End-to-end: an R0 tool call through the kernel's enforce path must not
    touch _create_execution_run / _complete_execution_run at all."""
    from friday_core.kernel.runtime import ExecutionKernel

    tools = MagicMock()
    tools.schemas.return_value = [_tool_schema("get_time")]
    tools.call.return_value = "monday 10:52 am"
    tools.get_risk_level.return_value = "R0"

    kernel = ExecutionKernel(tools=tools)
    kernel._mode = "enforce"

    create_calls = []
    complete_calls = []
    monkeypatch.setattr(kernel, "_create_execution_run",
                        lambda *a, **kw: create_calls.append(1) or "fake-run-id")
    monkeypatch.setattr(kernel, "_complete_execution_run",
                        lambda *a, **kw: complete_calls.append(1))

    result = kernel.execute_tool_sync(tool="get_time", arguments={})

    assert result == "monday 10:52 am"
    assert create_calls == [], "R0 tool call created an ExecutionRun (should be skipped)"
    assert complete_calls == [], "R0 tool call completed an ExecutionRun (should be skipped)"


def test_enforce_execute_still_records_r1_mutations(monkeypatch):
    """The audit trail must be fully intact for anything that isn't R0 — this
    is the actual safety-relevant boundary and must never be weakened."""
    from friday_core.kernel.runtime import ExecutionKernel

    tools = MagicMock()
    tools.schemas.return_value = [_tool_schema("take_note", ["text"], ["text"])]
    tools.call.return_value = "noted."
    tools.get_risk_level.return_value = "R1"

    kernel = ExecutionKernel(tools=tools)
    kernel._mode = "enforce"

    create_calls = []
    complete_calls = []
    monkeypatch.setattr(kernel, "_create_execution_run",
                        lambda *a, **kw: create_calls.append(1) or "fake-run-id")
    monkeypatch.setattr(kernel, "_complete_execution_run",
                        lambda *a, **kw: complete_calls.append(1))

    kernel.execute_tool_sync(tool="take_note", arguments={"text": "hi"})

    assert create_calls == [1]
    assert complete_calls == [1]


def test_enforce_execute_reads_operating_mode_only_once_per_call(monkeypatch):
    """get_mode() used to be called twice per tool invocation (EMERGENCY
    check, then LOCKED check) — verify it's now read once and reused."""
    from friday_core.kernel.runtime import ExecutionKernel
    from friday_core.kernel.modes import OperatingMode

    tools = MagicMock()
    tools.schemas.return_value = [_tool_schema("get_time")]
    tools.call.return_value = "ok"
    tools.get_risk_level.return_value = "R0"

    kernel = ExecutionKernel(tools=tools)
    kernel._mode = "enforce"

    calls = []
    def fake_get_mode():
        calls.append(1)
        return OperatingMode.LOCAL
    monkeypatch.setattr(kernel.modes, "get_mode", fake_get_mode)

    kernel.execute_tool_sync(tool="get_time", arguments={})

    assert len(calls) == 1, f"expected exactly one get_mode() call, got {len(calls)}"


# ── Skills.index() re-read every skill file from disk on every turn ────────

def test_skills_index_is_cached_when_directory_is_unchanged(tmp_path):
    from friday.skills import Skills

    cfg = MagicMock()
    cfg._root = str(tmp_path)
    cfg.skills.dir = "skills"
    skills = Skills(cfg)
    (skills.dir / "a.md").write_text("# a\n> does a thing\n", encoding="utf-8")

    read_calls = []
    orig_items = skills._items
    def counting_items():
        read_calls.append(1)
        return orig_items()
    skills._items = counting_items

    first = skills.index()
    second = skills.index()
    third = skills.index()

    assert first == second == third
    assert len(read_calls) == 1, (
        f"expected one real read across 3 calls with an unchanged dir, got {len(read_calls)}"
    )


def test_skills_index_invalidates_when_a_skill_is_added(tmp_path):
    from friday.skills import Skills

    cfg = MagicMock()
    cfg._root = str(tmp_path)
    cfg.skills.dir = "skills"
    skills = Skills(cfg)
    (skills.dir / "a.md").write_text("# a\n> does a thing\n", encoding="utf-8")

    first = skills.index()
    assert "a:" in first
    assert "b:" not in first

    (skills.dir / "b.md").write_text("# b\n> does another thing\n", encoding="utf-8")
    second = skills.index()
    assert "b:" in second


def test_skills_index_invalidates_when_a_skill_file_is_edited(tmp_path):
    """A pure directory-mtime cache would miss this — the per-file stat()
    signature must not."""
    from friday.skills import Skills
    import os

    cfg = MagicMock()
    cfg._root = str(tmp_path)
    cfg.skills.dir = "skills"
    skills = Skills(cfg)
    f = skills.dir / "a.md"
    f.write_text("# a\n> old description\n", encoding="utf-8")

    first = skills.index()
    assert "old description" in first

    # Force a distinct mtime (some filesystems have coarse mtime resolution).
    new_time = time.time() + 2
    f.write_text("# a\n> new description\n", encoding="utf-8")
    os.utime(f, (new_time, new_time))

    second = skills.index()
    assert "new description" in second
    assert "old description" not in second
