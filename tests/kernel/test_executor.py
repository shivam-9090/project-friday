"""tests/kernel/test_executor.py

Unit tests for StepExecutor.

Tests verify:
- Tool result is returned correctly
- Timeout is enforced (tool that sleeps longer than timeout returns error)
- Idempotency key prevents re-execution
- DB recording is best-effort (no crash if DB is unavailable)
- Events are published to EventBus
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR / "backend"))
sys.path.insert(0, str(ROOT_DIR))

import pytest
from friday_core.kernel.executor import (
    StepExecutor,
    StepIdempotencyConflictError,
    StepPermanentExecutionError,
    StepTransientExecutionError,
)
from friday_core.kernel.models import ExecutionStep


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_adapter(result: str = "ok") -> MagicMock:
    adapter = MagicMock()
    adapter.call.return_value = result
    return adapter


def _make_step(tool: str = "get_time", timeout: int = 5, idem_key=None) -> ExecutionStep:
    return ExecutionStep(
        tool=tool,
        arguments={},
        risk="R0",
        timeout_seconds=timeout,
        idempotency_key=idem_key,
    )


# ── Basic execution ───────────────────────────────────────────────────────────

def test_executor_returns_tool_result():
    adapter = _make_adapter("15:30 IST")
    executor = StepExecutor(adapter=adapter)
    step = _make_step("get_time")
    with patch.object(executor, "_record_step"):
        result = executor.execute_sync(step)
    assert result == "15:30 IST"
    adapter.call.assert_called_once_with("get_time", {})


def test_executor_passes_arguments():
    adapter = _make_adapter("opened")
    executor = StepExecutor(adapter=adapter)
    step = ExecutionStep(tool="open_app", arguments={"app": "spotify"}, risk="R2")
    with patch.object(executor, "_record_step"):
        executor.execute_sync(step)
    adapter.call.assert_called_once_with("open_app", {"app": "spotify"})


def test_executor_returns_error_string_on_tool_failure():
    adapter = MagicMock()
    adapter.call.side_effect = RuntimeError("tool crashed")
    executor = StepExecutor(adapter=adapter)
    step = _make_step()
    with patch.object(executor, "_record_step"):
        result = executor.execute_sync(step)
    assert "crashed" in result or "failed" in result


def test_executor_can_raise_typed_failures_for_fvpu():
    transient_adapter = MagicMock()
    transient_adapter.call.side_effect = ConnectionError("offline")
    permanent_adapter = MagicMock()
    permanent_adapter.call.side_effect = ValueError("bad request")

    with patch.object(StepExecutor, "_record_step"):
        with pytest.raises(StepTransientExecutionError, match="offline"):
            StepExecutor(transient_adapter).execute_sync(
                _make_step(), raise_on_error=True,
            )
        with pytest.raises(StepPermanentExecutionError, match="bad request"):
            StepExecutor(permanent_adapter).execute_sync(
                _make_step(), raise_on_error=True,
            )


# ── Timeout ───────────────────────────────────────────────────────────────────

def test_executor_enforces_timeout():
    def _slow_tool(name, args):
        time.sleep(5)
        return "done"

    adapter = MagicMock()
    adapter.call.side_effect = _slow_tool

    executor = StepExecutor(adapter=adapter)
    step = _make_step(timeout=1)  # 1 second timeout
    with patch.object(executor, "_record_step"):
        result = executor.execute_sync(step)
    assert "timed out" in result.lower() or "timeout" in result.lower()


# ── on_timeout callback ────────────────────────────────────────────────────────
#
# Without this, a step whose tool has its OWN longer internal timeout (e.g.
# run_shell's shell_timeout, configurable up to 30 minutes, vs. the kernel's
# flat risk-tier timeout of 120s for R3) reported "timed out" to the caller
# while the real subprocess kept running completely unsupervised for however
# much longer its own timeout allowed — nothing ever called cancel_run().

def test_on_timeout_callback_is_invoked_on_timeout():
    def _slow_tool(name, args):
        time.sleep(5)
        return "done"

    adapter = MagicMock()
    adapter.call.side_effect = _slow_tool
    on_timeout = MagicMock()

    executor = StepExecutor(adapter=adapter, on_timeout=on_timeout)
    step = _make_step(timeout=1)
    with patch.object(executor, "_record_step"):
        result = executor.execute_sync(step)

    assert "timed out" in result.lower()
    on_timeout.assert_called_once()


def test_on_timeout_callback_not_invoked_on_success():
    adapter = _make_adapter("done")
    on_timeout = MagicMock()
    executor = StepExecutor(adapter=adapter, on_timeout=on_timeout)
    step = _make_step(timeout=5)
    with patch.object(executor, "_record_step"):
        executor.execute_sync(step)
    on_timeout.assert_not_called()


def test_on_timeout_callback_not_invoked_on_a_normal_tool_error():
    adapter = MagicMock()
    adapter.call.side_effect = RuntimeError("tool crashed")
    on_timeout = MagicMock()
    executor = StepExecutor(adapter=adapter, on_timeout=on_timeout)
    step = _make_step()
    with patch.object(executor, "_record_step"):
        executor.execute_sync(step)
    on_timeout.assert_not_called()


def test_on_timeout_exception_does_not_mask_the_timeout_result():
    def _slow_tool(name, args):
        time.sleep(5)
        return "done"

    adapter = MagicMock()
    adapter.call.side_effect = _slow_tool
    on_timeout = MagicMock(side_effect=RuntimeError("cancel_run blew up"))

    executor = StepExecutor(adapter=adapter, on_timeout=on_timeout)
    step = _make_step(timeout=1)
    with patch.object(executor, "_record_step"):
        result = executor.execute_sync(step)  # must not raise

    assert "timed out" in result.lower()
    on_timeout.assert_called_once()


# ── Idempotency ───────────────────────────────────────────────────────────────

def test_idempotency_returns_cached_result():
    adapter = _make_adapter("fresh result")
    executor = StepExecutor(adapter=adapter)

    with patch.object(executor, "_check_idempotency", return_value="cached result"):
        with patch.object(executor, "_record_step"):
            result = executor.execute_sync(_make_step(idem_key="idem-123"))

    assert result == "cached result"
    adapter.call.assert_not_called()


def test_idempotency_none_calls_tool():
    adapter = _make_adapter("fresh")
    executor = StepExecutor(adapter=adapter)

    with patch.object(executor, "_check_idempotency", return_value=None):
        with patch.object(executor, "_record_step"):
            result = executor.execute_sync(_make_step(idem_key="idem-456"))

    assert result == "fresh"
    adapter.call.assert_called_once()


def test_idempotency_conflict_fails_closed_without_dispatch():
    adapter = _make_adapter("fresh")
    executor = StepExecutor(adapter=adapter)

    with patch.object(
        executor,
        "_check_idempotency",
        side_effect=StepIdempotencyConflictError("different request"),
    ):
        result = executor.execute_sync(_make_step(idem_key="shared"))

    assert "different request" in result
    adapter.call.assert_not_called()


# ── DB recording best-effort ──────────────────────────────────────────────────

def test_db_failure_does_not_crash_execution():
    adapter = _make_adapter("ok")
    executor = StepExecutor(adapter=adapter)
    step = _make_step()
    # _record_step raises — should be silently absorbed
    with patch.object(executor, "_record_step", side_effect=Exception("DB down")):
        result = executor.execute_sync(step)
    assert result == "ok"


# ── EventBus ──────────────────────────────────────────────────────────────────

def test_events_published_on_success():
    adapter = _make_adapter("done")
    bus = MagicMock()
    executor = StepExecutor(adapter=adapter, event_bus=bus)
    step = _make_step()
    with patch.object(executor, "_record_step"):
        executor.execute_sync(step, request_id="req-1")
    # tool.started and tool.completed should have been published
    assert bus.publish.call_count == 2
    events = [c.args[1]["event"] for c in bus.publish.call_args_list]
    assert "tool.started" in events
    assert "tool.completed" in events


def test_events_published_on_failure():
    adapter = MagicMock()
    adapter.call.side_effect = ValueError("bad arg")
    bus = MagicMock()
    executor = StepExecutor(adapter=adapter, event_bus=bus)
    step = _make_step()
    with patch.object(executor, "_record_step"):
        executor.execute_sync(step)
    events = [c.args[1]["event"] for c in bus.publish.call_args_list]
    assert "tool.started" in events
    assert "tool.failed" in events
