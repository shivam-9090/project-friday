"""friday_core/kernel/executor.py

The Friday Execution Kernel — step-level tool executor.

Responsibilities:
- Run one ExecutionStep via the LegacyToolAdapter
- Enforce timeouts (asyncio.wait_for / threading.Timer for sync tools)
- Record every step to the execution_steps DB table
- Publish kernel events to the EventBus
- Handle idempotency (don't re-run a step with the same idempotency_key)

The Executor is called by Runtime.execute_tool_sync() for every tool call
that Brain decides to make. It is the only place where real side effects
occur.
"""
from __future__ import annotations

import datetime
import threading
import uuid
from typing import Any, Callable, Optional

from friday_core.kernel.events import KernelEvent
from friday_core.kernel.models import ExecutionStep


class StepExecutionError(RuntimeError):
    """Typed execution failure used by FVPU retry classification."""


class StepTransientExecutionError(StepExecutionError):
    """Failure class that a bounded retry policy may execute again."""


class StepPermanentExecutionError(StepExecutionError):
    """Failure class that must not be retried unchanged."""


class StepIdempotencyConflictError(StepPermanentExecutionError):
    """An idempotency key was reused for a different tool request."""


class StepExecutor:
    """Executes one ExecutionStep and records the result to the database.

    Usage (from Runtime):
        executor = StepExecutor(adapter, event_bus, run_id)
        result = executor.execute_sync(step, context)
    """

    def __init__(
        self,
        adapter,              # LegacyToolAdapter
        event_bus=None,       # friday_core.event_bus.EventBus or None
        run_id: str | None = None,
        record_to_db: bool = True,
        on_timeout: Optional[Callable[[], None]] = None,
    ):
        """
        Args:
            record_to_db: When False, skips the idempotency-key DB lookup and
                the execution_steps INSERT — both synchronous Postgres round
                trips. Used by the kernel for R0 (read-only) tool calls, which
                have no side effect to make idempotent and nothing reads their
                step records today. Defaults to True so every other caller
                keeps the full audit trail unchanged.
            on_timeout: Called when _call_with_timeout's hard wall-clock join
                times out. Without this, a step whose underlying tool has its
                OWN longer internal timeout (e.g. run_shell's shell_timeout,
                configurable up to 30 minutes, vs. the kernel's flat
                risk-tier timeout of 120s for R3) reports "timed out" to the
                caller while the real subprocess — registered with the
                kernel via register_process — keeps running completely
                unsupervised for however much longer its own timeout allows.
                Pass e.g. `lambda: kernel.cancel_run(run_id)` so a reported
                timeout actually stops the real work, not just the wait.
        """
        self._adapter = adapter
        self._event_bus = event_bus
        self._run_id = run_id or uuid.uuid4().hex[:12]
        self._record_to_db = record_to_db
        self._on_timeout = on_timeout

    # ── Public API (synchronous) ─────────────────────────────────────────

    def execute_sync(
        self,
        step: ExecutionStep,
        conversation_id: str | None = None,
        request_id: str | None = None,
        *,
        raise_on_error: bool = False,
    ) -> str:
        """Execute one step synchronously with timeout enforcement.

        Returns:
            Result string from the tool (or an error string).
        """
        # Idempotency check: don't re-run if we already have a result
        if step.idempotency_key and self._record_to_db:
            try:
                cached = self._check_idempotency(step.idempotency_key, step)
            except StepIdempotencyConflictError as exc:
                if raise_on_error:
                    raise
                return f"Error: {exc}"
            if cached is not None:
                return cached

        self._emit("tool.started", step, request_id=request_id, conversation_id=conversation_id)
        started = datetime.datetime.utcnow()
        result = ""
        error = None
        failure: StepExecutionError | None = None

        try:
            # Set the current run ID on the adapter so tools can register their processes
            if hasattr(self._adapter, "set_current_run_id"):
                self._adapter.set_current_run_id(self._run_id)
            # Synchronous timeout using threading.Timer
            result = self._call_with_timeout(step.tool, step.arguments, step.timeout_seconds)
        except TimeoutError:
            error = f"Tool '{step.tool}' timed out after {step.timeout_seconds}s"
            result = error
            failure = StepTransientExecutionError(error)
            if self._on_timeout is not None:
                try:
                    self._on_timeout()
                except Exception:  # noqa: BLE001 — never mask the real timeout on cleanup failure
                    pass
        except Exception as e:  # noqa: BLE001
            error = f"Tool '{step.tool}' raised: {e}"
            result = error
            failure_type = (
                StepTransientExecutionError
                if isinstance(e, (StepTransientExecutionError, TimeoutError, ConnectionError))
                else StepPermanentExecutionError
            )
            failure = failure_type(error)
            failure.__cause__ = e

        completed = datetime.datetime.utcnow()

        # Record to DB (best-effort: never fail the tool call because of DB)
        if self._record_to_db:
            try:
                self._record_step(step, result, error, started, completed, conversation_id)
            except Exception:  # noqa: BLE001
                pass

        if error:
            self._emit("tool.failed", step, request_id=request_id, conversation_id=conversation_id,
                       payload={"error": error})
        else:
            self._emit("tool.completed", step, request_id=request_id, conversation_id=conversation_id,
                       payload={"result": result[:200]})

        if failure is not None and raise_on_error:
            raise failure
        return result

    # ── Timeout ──────────────────────────────────────────────────────────

    def _call_with_timeout(self, name: str, args: dict, timeout: int) -> str:
        """Call a tool with a hard wall-clock timeout.

        Uses threading because ToolRegistry.call() is synchronous and may
        block (e.g. subprocess, HTTP request).
        """
        result_container: list[Any] = []
        error_container: list[Any] = []

        def _target():
            try:
                result_container.append(self._adapter.call(name, args))
            except Exception as e:  # noqa: BLE001
                error_container.append(e)

        t = threading.Thread(target=_target, daemon=True)
        t.start()
        t.join(timeout)

        if t.is_alive():
            raise TimeoutError(f"'{name}' did not complete in {timeout}s")
        if error_container:
            raise error_container[0]
        return result_container[0] if result_container else ""

    # ── Idempotency ──────────────────────────────────────────────────────

    def _check_idempotency(
        self,
        key: str,
        step: ExecutionStep | None = None,
    ) -> str | None:
        """Check if a step with this idempotency key already ran. Returns prior result or None."""
        from friday_core.database import run_db_sync, async_session_maker, ExecutionStepRecord
        from sqlalchemy import select

        async def _query():
            async with async_session_maker() as session:
                stmt = (
                    select(ExecutionStepRecord)
                    .where(ExecutionStepRecord.idempotency_key == key)
                    .where(ExecutionStepRecord.error.is_(None))
                    .order_by(ExecutionStepRecord.started_at.desc())
                    .limit(1)
                )
                res = await session.execute(stmt)
                record = res.scalar_one_or_none()
                if record is None:
                    return None
                if step is not None and (
                    record.tool_name != step.tool
                    or (record.arguments or {}) != step.arguments
                ):
                    raise StepIdempotencyConflictError(
                        f"idempotency_key '{key}' belongs to a different tool request"
                    )
                return record.result

        try:
            return run_db_sync(_query())
        except StepIdempotencyConflictError:
            raise
        except Exception:  # noqa: BLE001
            return None

    # ── DB Recording ─────────────────────────────────────────────────────

    def _record_step(
        self,
        step: ExecutionStep,
        result: str,
        error: str | None,
        started: datetime.datetime,
        completed: datetime.datetime,
        conversation_id: str | None,
    ) -> None:
        """Write step execution record to execution_steps table."""
        from friday_core.database import run_db_sync, async_session_maker, ExecutionStepRecord

        async def _write():
            try:
                parsed_run_id = uuid.UUID(str(self._run_id))
            except (ValueError, TypeError):
                parsed_run_id = None

            async with async_session_maker() as session:
                record = ExecutionStepRecord(
                    run_id=parsed_run_id,
                    step_id=step.id,
                    tool_name=step.tool,
                    arguments=step.arguments,
                    risk_level=step.risk,
                    device=step.device,
                    timeout_seconds=step.timeout_seconds,
                    run_in_background=step.run_in_background,
                    result=result[:4000] if result else None,
                    error=error,
                    started_at=started,
                    completed_at=completed,
                    retries=step.retries,
                    idempotency_key=step.idempotency_key,
                )
                session.add(record)
                await session.commit()

        try:
            run_db_sync(_write())
        except Exception:  # noqa: BLE001
            pass  # DB recording is best-effort; never fail a tool call because of it

    # ── Events ───────────────────────────────────────────────────────────

    def _emit(
        self,
        event_type: str,
        step: ExecutionStep,
        request_id: str | None = None,
        conversation_id: str | None = None,
        payload: dict | None = None,
    ) -> None:
        """Publish a kernel event to the EventBus (fire-and-forget)."""
        if self._event_bus is None:
            return
        try:
            event = KernelEvent(
                event=event_type,  # type: ignore[arg-type]
                request_id=request_id or self._run_id,
                conversation_id=str(conversation_id) if conversation_id else None,
                payload={
                    "tool": step.tool,
                    "risk": step.risk,
                    **(payload or {}),
                },
            )
            self._event_bus.publish("kernel", event.as_dict())
        except Exception:  # noqa: BLE001
            pass
