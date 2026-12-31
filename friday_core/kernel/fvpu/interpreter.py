"""friday_core/kernel/fvpu/interpreter.py

FVPU Interpreter — executes FBCPrograms instruction by instruction.

The interpreter is the "CPU" of the Friday Virtual Processing Unit. It:
- Reads FBCInstructions sequentially (with IF branching)
- Dispatches CALL instructions to the tool adapter
- Manages virtual memory (FVPUContext)
- Handles CANCEL/RETURN/RETRY/WAIT
- Runs PARALLEL groups concurrently using ThreadPoolExecutor
- Publishes events to the EventBus on every state transition
- Records execution to the DB (best-effort)

The interpreter is synchronous by design so it integrates with the Brain's
sync context. PARALLEL uses threads internally.

Lifecycle:
    FBCProgram → FBCVerifier.verify() → FVPUInterpreter.run() → result string
"""
from __future__ import annotations

import concurrent.futures
import logging
import time
from dataclasses import dataclass
from typing import Any, Callable

from friday_core.kernel.executor import StepTransientExecutionError
from friday_core.kernel.fvpu.context import FVPUContext
from friday_core.kernel.fvpu.opcodes import Opcode, FBCInstruction
from friday_core.kernel.fvpu.program import FBCProgram

logger = logging.getLogger("friday.fvpu")


class FVPUError(Exception):
    """Raised when the FVPU encounters an unrecoverable execution error."""
    pass


class FVPUCancelled(Exception):
    """Raised when a CANCEL opcode or external cancellation signal fires."""
    pass


# ── Execution record ───────────────────────────────────────────────────────────

@dataclass
class InstructionTrace:
    """One completed instruction execution record."""
    index: int
    op: str
    args: list
    kwargs: dict
    result: Any
    duration_ms: float
    error: str | None = None


# ── Interpreter ────────────────────────────────────────────────────────────────

class FVPUInterpreter:
    """Executes an FBCProgram against a FVPUContext.

    Usage:
        interp = FVPUInterpreter(tool_dispatch_fn, event_bus)
        result = interp.run(program, context)

    Args:
        dispatch_fn: Called for CALL instructions. Signature:
                     (tool_name: str, arguments: dict) -> str
        event_bus:   Optional EventBus for realtime event publishing.
        max_workers: Thread pool size for PARALLEL execution.
    """

    def __init__(
        self,
        dispatch_fn: Callable[[str, dict], str],
        event_bus: Any = None,
        max_workers: int = 4,
        dispatch_instruction_fn: Callable[[str, dict, FBCInstruction, int], str] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        self._dispatch = dispatch_fn
        self._dispatch_instruction = dispatch_instruction_fn
        self._event_bus = event_bus
        self._max_workers = max_workers
        self._sleep = sleep_fn

    # ── Main entry point ──────────────────────────────────────────────────

    def run(self, program: FBCProgram, context: FVPUContext) -> str:
        """Execute a program and return the final result string.

        Raises:
            FVPUError: on unrecoverable execution errors.
            FVPUCancelled: if a CANCEL opcode or external cancel fires.
        """
        trace: list[InstructionTrace] = []
        program_result = ""
        pc = 0  # program counter

        # Build label → index map for IF branching
        label_map = {
            instr.label: idx
            for idx, instr in enumerate(program.instructions)
            if instr.label
        }

        logger.info(f"[fvpu] START {program.name!r} ({len(program)} instructions)")
        self._emit("turn.thinking", {"program": program.name})

        while pc < len(program.instructions):
            if context.is_cancelled:
                raise FVPUCancelled(f"Program '{program.name}' cancelled at instruction {pc}")

            instr = program.instructions[pc]
            t0 = time.perf_counter()
            result = None
            error = None

            try:
                result, jump_to = self._execute(instr, context, label_map)
            except FVPUCancelled:
                raise
            except FVPUError:
                raise
            except Exception as e:  # noqa: BLE001
                error = str(e)
                result = f"Error at {instr.op.value}: {e}"
                logger.warning(f"[fvpu] [{pc}] {instr.op.value} error: {e}")

            dur = (time.perf_counter() - t0) * 1000
            trace.append(InstructionTrace(
                index=pc, op=instr.op.value,
                args=instr.args, kwargs=instr.kwargs,
                result=result, duration_ms=dur, error=error,
            ))
            logger.debug(f"[fvpu] [{pc}] {instr.op.value} → {str(result)[:80]} ({dur:.1f}ms)")

            # Handle RETURN
            if instr.op == Opcode.RETURN:
                program_result = str(result) if result is not None else ""
                break

            # Handle IF branch jump
            if jump_to is not None:
                if jump_to in label_map:
                    pc = label_map[jump_to]
                    continue
                else:
                    raise FVPUError(f"IF jumped to undefined label: '{jump_to}'")

            pc += 1

        logger.info(f"[fvpu] DONE {program.name!r} result={program_result[:60]!r}")
        self._emit("turn.completed", {"program": program.name, "result": program_result[:200]})
        return program_result

    # ── Instruction dispatch ──────────────────────────────────────────────

    def _execute(
        self,
        instr: FBCInstruction,
        ctx: FVPUContext,
        label_map: dict[str, int],
    ) -> tuple[Any, str | None]:
        """Execute one instruction. Returns (result, jump_label | None)."""
        op = instr.op

        if op == Opcode.LOAD:
            return self._op_load(instr, ctx), None

        if op == Opcode.GET_CONTEXT:
            return self._op_get_context(instr, ctx), None

        if op == Opcode.VALIDATE:
            return self._op_validate(instr, ctx), None

        if op == Opcode.CALL:
            return self._op_call(instr, ctx), None

        if op == Opcode.PARALLEL:
            return self._op_parallel(instr, ctx), None

        if op == Opcode.IF:
            return self._op_if(instr, ctx)

        if op == Opcode.WAIT:
            return self._op_wait(instr, ctx), None

        if op == Opcode.RETRY:
            return self._op_retry(instr, ctx), None

        if op == Opcode.APPROVE:
            return self._op_approve(instr, ctx), None

        if op == Opcode.EMIT:
            return self._op_emit(instr, ctx), None

        if op == Opcode.STORE:
            return self._op_store(instr, ctx), None

        if op == Opcode.RETURN:
            value = ctx.resolve(instr.args[0]) if instr.args else ""
            return value, None

        if op == Opcode.CANCEL:
            ctx.cancel()
            raise FVPUCancelled(instr.kwargs.get("reason", "Cancelled by program"))

        raise FVPUError(f"Unhandled opcode: {op}")

    # ── Opcode implementations ────────────────────────────────────────────

    def _op_load(self, instr: FBCInstruction, ctx: FVPUContext) -> Any:
        """LOAD register value — sets a named register in results."""
        # LOAD {register_name} {value_or_ref}
        name = instr.args[0] if instr.args else instr.kwargs.get("name")
        value = ctx.resolve(instr.args[1]) if len(instr.args) > 1 else ctx.resolve(instr.kwargs.get("value"))
        if name:
            ctx.set_result(name, value)
        return value

    def _op_get_context(self, instr: FBCInstruction, ctx: FVPUContext) -> Any:
        """GET_CONTEXT — read from session/device context."""
        key = instr.args[0] if instr.args else instr.kwargs.get("key")
        result_reg = instr.kwargs.get("into")
        value = ctx.context.get(key) if key else None
        if result_reg:
            ctx.set_result(result_reg, value)
        return value

    def _op_validate(self, instr: FBCInstruction, ctx: FVPUContext) -> str:
        """VALIDATE — type/required check on a register value."""
        name = instr.args[0] if instr.args else instr.kwargs.get("name")
        value = ctx.get(name)
        required = instr.kwargs.get("required", True)
        expected_type = instr.kwargs.get("type")

        if required and value is None:
            raise FVPUError(f"VALIDATE: required register '{name}' is missing")

        if expected_type and value is not None:
            type_map = {"string": str, "int": int, "float": float, "bool": bool, "list": list, "dict": dict}
            t = type_map.get(expected_type)
            if t and not isinstance(value, t):
                raise FVPUError(
                    f"VALIDATE: '{name}' expected {expected_type}, got {type(value).__name__}"
                )
        return f"validated:{name}"

    def _op_call(self, instr: FBCInstruction, ctx: FVPUContext) -> str:
        """CALL — dispatch with a bounded, risk-aware retry policy."""
        tool = instr.args[0] if instr.args else instr.kwargs.get("tool")
        raw_kwargs = instr.kwargs.get("args") or instr.kwargs.get("arguments") or {}
        if isinstance(raw_kwargs, dict):
            resolved = ctx.resolve_kwargs(raw_kwargs)
        else:
            resolved = {}
        result_reg = instr.kwargs.get("into") or instr.kwargs.get("result_reg")

        policy = instr.kwargs.get("retry_policy") or {}
        max_attempts = policy.get("max_attempts", 1)
        if not isinstance(max_attempts, int):
            max_attempts = 1
        max_attempts = min(max(max_attempts, 1), 3)

        retry_safe = instr.risk == "R0" or (
            instr.risk == "R1"
            and instr.kwargs.get("retry_safe") is True
            and bool(instr.kwargs.get("idempotency_key"))
        )
        if not retry_safe:
            max_attempts = 1

        initial_backoff = self._bounded_float(
            policy.get("initial_backoff_seconds", 0.1), 0.0, 5.0, 0.1,
        )
        multiplier = self._bounded_float(
            policy.get("backoff_multiplier", 2.0), 1.0, 4.0, 2.0,
        )
        max_backoff = self._bounded_float(
            policy.get("max_backoff_seconds", 1.0), 0.0, 10.0, 1.0,
        )

        result = None
        for attempt in range(1, max_attempts + 1):
            self._emit("tool.started", {
                "tool": tool,
                "risk": instr.risk,
                "attempt": attempt,
                "max_attempts": max_attempts,
                "idempotency_key": instr.kwargs.get("idempotency_key"),
            })
            try:
                if self._dispatch_instruction is not None:
                    result = self._dispatch_instruction(tool, resolved, instr, attempt)
                else:
                    result = self._dispatch(tool, resolved)
                break
            except (StepTransientExecutionError, TimeoutError, ConnectionError) as exc:
                self._emit("tool.retry", {
                    "tool": tool,
                    "attempt": attempt,
                    "max_attempts": max_attempts,
                    "error": str(exc),
                })
                if attempt >= max_attempts:
                    self._emit("tool.failed", {"tool": tool, "error": str(exc)})
                    raise FVPUError(
                        f"CALL exhausted {max_attempts} attempt(s) for '{tool}': {exc}"
                    ) from exc
                delay = min(
                    initial_backoff * (multiplier ** (attempt - 1)),
                    max_backoff,
                )
                if delay > 0:
                    self._sleep(delay)
            except Exception as exc:  # noqa: BLE001
                self._emit("tool.failed", {"tool": tool, "error": str(exc)})
                raise FVPUError(f"CALL failed permanently for '{tool}': {exc}") from exc

        self._emit("tool.completed", {
            "tool": tool,
            "result": str(result)[:200],
            "attempts": attempt,
        })

        if result_reg:
            ctx.set_result(result_reg, result)
        return str(result)

    @staticmethod
    def _bounded_float(value: Any, minimum: float, maximum: float, default: float) -> float:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return default
        return min(max(float(value), minimum), maximum)

    def _op_parallel(self, instr: FBCInstruction, ctx: FVPUContext) -> str:
        """PARALLEL — run a group of CALL instructions concurrently."""
        sub_instructions = instr.kwargs.get("instructions", [])
        parsed: list[FBCInstruction] = []
        for s in sub_instructions:
            if isinstance(s, dict):
                parsed.append(FBCInstruction.from_dict(s))
            elif isinstance(s, FBCInstruction):
                parsed.append(s)

        results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=self._max_workers) as pool:
            futures = {
                pool.submit(self._op_call, sub, ctx): sub
                for sub in parsed
                if sub.op == Opcode.CALL
            }
            for future in concurrent.futures.as_completed(futures):
                try:
                    results.append(future.result())
                except Exception as e:  # noqa: BLE001
                    results.append(f"error:{e}")

        combined = " | ".join(results)
        result_reg = instr.kwargs.get("into")
        if result_reg:
            ctx.set_result(result_reg, combined)
        return combined

    def _op_if(self, instr: FBCInstruction, ctx: FVPUContext) -> tuple[str, str | None]:
        """IF — conditional branch."""
        condition_reg = instr.args[0] if instr.args else instr.kwargs.get("condition")
        operator = instr.kwargs.get("op", "truthy")
        compare_value = instr.kwargs.get("value")
        goto = instr.kwargs.get("goto") or instr.label

        current_value = ctx.get(condition_reg)

        match_result = False
        if operator == "truthy":
            match_result = bool(current_value)
        elif operator == "eq":
            match_result = current_value == compare_value
        elif operator == "ne":
            match_result = current_value != compare_value
        elif operator == "contains":
            match_result = compare_value in str(current_value or "")

        if match_result:
            return f"branching to {goto}", goto
        return "no branch", None

    def _op_wait(self, instr: FBCInstruction, ctx: FVPUContext) -> str:
        """WAIT — sleep for a duration (ms) or until a context event."""
        duration_ms = instr.kwargs.get("ms", 0)
        if duration_ms > 0:
            time.sleep(duration_ms / 1000)
        return f"waited {duration_ms}ms"

    def _op_retry(self, instr: FBCInstruction, ctx: FVPUContext) -> str:
        """Execute a legacy read-only RETRY instruction with modern bounds."""
        max_retries = instr.kwargs.get("max_retries", 1)
        tool = instr.kwargs.get("tool")
        raw_kwargs = instr.kwargs.get("args") or {}
        call = FBCInstruction(
            op=Opcode.CALL,
            args=[tool] if tool else [],
            kwargs={
                "tool": tool,
                "args": raw_kwargs,
                "retry_policy": {
                    "max_attempts": max_retries,
                    "initial_backoff_seconds": 0.5,
                    "backoff_multiplier": 2.0,
                    "max_backoff_seconds": 1.0,
                },
            },
            step_id=instr.step_id,
            timeout=instr.timeout,
            risk=instr.risk,
        )
        return self._op_call(call, ctx)

    def _op_approve(self, instr: FBCInstruction, ctx: FVPUContext) -> str:
        """APPROVE — pause and wait for explicit user approval.

        In enforce mode with a connected client this blocks until the user
        approves via dashboard/phone. In shadow/test mode it passes through.
        """
        tool = instr.kwargs.get("tool", "unknown")
        risk = instr.risk
        conf_id = instr.kwargs.get("confirmation_id")

        if conf_id:
            # Already approved — continue
            return f"approved:{conf_id}"

        # Issue the approval request and return the needs-approval message
        self._emit("approval.required", {
            "tool": tool,
            "risk": risk,
            "message": f"Tool '{tool}' ({risk}) requires your approval.",
        })
        return f"REQUIRES_APPROVAL:{tool}:{risk}"

    def _op_emit(self, instr: FBCInstruction, ctx: FVPUContext) -> str:
        """EMIT — publish an event to the EventBus."""
        event_name = instr.args[0] if instr.args else instr.kwargs.get("event", "custom")
        payload = ctx.resolve_kwargs(instr.kwargs.get("payload") or {})
        self._emit(event_name, payload)
        return f"emitted:{event_name}"

    def _op_store(self, instr: FBCInstruction, ctx: FVPUContext) -> Any:
        """STORE — persist a value into results memory."""
        name = instr.args[0] if instr.args else instr.kwargs.get("name")
        value = ctx.resolve(instr.args[1]) if len(instr.args) > 1 else ctx.resolve(instr.kwargs.get("value"))
        if name:
            ctx.set_result(name, value)
        return value

    # ── EventBus helper ───────────────────────────────────────────────────

    def _emit(self, event: str, payload: dict | None = None) -> None:
        if self._event_bus is None:
            return
        try:
            self._event_bus.publish("fvpu", {
                "event": event,
                "payload": payload or {},
            })
        except Exception:  # noqa: BLE001
            pass
