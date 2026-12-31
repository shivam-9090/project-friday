"""tests/kernel/fvpu/test_interpreter.py

Unit tests for the FVPU interpreter, context, and verifier.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(ROOT_DIR / "backend"))
sys.path.insert(0, str(ROOT_DIR))

import pytest
from friday_core.kernel.fvpu.context import FVPUContext
from friday_core.kernel.fvpu.opcodes import Opcode, FBCInstruction
from friday_core.kernel.fvpu.program import FBCProgram
from friday_core.kernel.fvpu.verifier import FBCVerifier
from friday_core.kernel.fvpu.interpreter import (
    FVPUCancelled,
    FVPUError,
    FVPUInterpreter,
)
from friday_core.kernel.executor import (
    StepPermanentExecutionError,
    StepTransientExecutionError,
)


# ── Context Tests ─────────────────────────────────────────────────────────────

def test_context_register_access():
    ctx = FVPUContext(
        constants={"a": 1},
        inputs={"b": 2},
        context={"c": 3},
    )
    assert ctx.get("a") == 1
    assert ctx.get("b") == 2
    assert ctx.get("c") == 3

    # Priority results -> inputs -> constants -> context
    ctx.set_result("a", 100)
    assert ctx.get("a") == 100


def test_context_resolution():
    ctx = FVPUContext(inputs={"project": "friday"})
    assert ctx.resolve("vscode") == "vscode"
    assert ctx.resolve("$project") == "friday"
    assert ctx.resolve("$unknown") == "$unknown"


# ── Verifier Tests ────────────────────────────────────────────────────────────

def test_verifier_detects_unknown_op():
    instr = FBCInstruction(op=Opcode.CALL)
    instr.op = "INVALID"  # bypass __post_init__ verification
    
    prog = FBCProgram(name="bad_prog", instructions=[instr])
    verifier = FBCVerifier()
    result = verifier.verify(prog)
    assert not result.ok
    assert any("Unknown opcode" in e for e in result.errors)


def test_verifier_detects_missing_approve_gate():
    instr = FBCInstruction(op=Opcode.CALL, args=["run_shell"], risk="R3")
    prog = FBCProgram(name="unsafe_prog", instructions=[instr])
    verifier = FBCVerifier()
    result = verifier.verify(prog)
    assert not result.ok
    assert any("no APPROVE instruction precedes it" in e for e in result.errors)


def test_verifier_accepts_unsafe_with_approve_gate():
    instr_approve = FBCInstruction(op=Opcode.APPROVE, risk="R3")
    instr_call = FBCInstruction(op=Opcode.CALL, args=["run_shell"], risk="R3")
    prog = FBCProgram(name="safe_prog", instructions=[instr_approve, instr_call])
    verifier = FBCVerifier()
    result = verifier.verify(prog)
    assert result.ok


def test_verifier_checks_tools_inside_parallel_blocks():
    parallel = FBCInstruction(
        op=Opcode.PARALLEL,
        kwargs={
            "instructions": [{
                "op": "CALL",
                "args": ["missing_tool"],
                "kwargs": {"tool": "missing_tool", "args": {}},
                "risk": "R0",
            }],
        },
    )
    result = FBCVerifier(known_tools={"get_time"}).verify(
        FBCProgram(name="bad-parallel", instructions=[parallel])
    )
    assert not result.ok
    assert any("PARALLEL CALL references unknown tool" in error for error in result.errors)


def test_verifier_rejects_unsafe_or_unbounded_call_retries():
    unsafe = FBCInstruction(
        op=Opcode.CALL,
        args=["open_app"],
        risk="R2",
        kwargs={"retry_policy": {"max_attempts": 2}},
    )
    unbounded = FBCInstruction(
        op=Opcode.CALL,
        args=["get_time"],
        risk="R0",
        kwargs={"retry_policy": {"max_attempts": 99}},
    )

    unsafe_result = FBCVerifier().verify(FBCProgram(name="unsafe", instructions=[unsafe]))
    unbounded_result = FBCVerifier().verify(FBCProgram(name="unbounded", instructions=[unbounded]))

    assert any("automatic retries are unsafe" in error for error in unsafe_result.errors)
    assert any("max_attempts" in error for error in unbounded_result.errors)


def test_verifier_allows_retry_safe_r1_with_idempotency_key():
    call = FBCInstruction(
        op=Opcode.CALL,
        args=["set_preference"],
        risk="R1",
        kwargs={
            "retry_policy": {"max_attempts": 2},
            "retry_safe": True,
            "idempotency_key": "preference-1",
        },
    )
    assert FBCVerifier(known_tools={"set_preference"}).verify(
        FBCProgram(name="safe-retry", instructions=[call])
    ).ok


def test_verifier_restricts_legacy_retry_to_bounded_r0_tools():
    retry = FBCInstruction(
        op=Opcode.RETRY,
        risk="R2",
        kwargs={"tool": "open_app", "max_retries": 4},
    )
    result = FBCVerifier(known_tools={"open_app"}).verify(
        FBCProgram(name="legacy-retry", instructions=[retry])
    )
    assert not result.ok
    assert any("1 to 3" in error for error in result.errors)
    assert any("restricted to R0" in error for error in result.errors)


# ── Interpreter Tests ─────────────────────────────────────────────────────────

def test_interpreter_basic_flow():
    # Sequence: LOAD a 10, LOAD b 20, RETURN a
    prog = FBCProgram(name="math_prog", instructions=[
        FBCInstruction(op=Opcode.LOAD, args=["a", 10]),
        FBCInstruction(op=Opcode.LOAD, args=["b", 20]),
        FBCInstruction(op=Opcode.RETURN, args=["$a"]),
    ])

    dispatcher = MagicMock()
    interpreter = FVPUInterpreter(dispatch_fn=dispatcher)
    ctx = FVPUContext()
    
    res = interpreter.run(prog, ctx)
    assert res == "10"
    assert ctx.get("a") == 10
    assert ctx.get("b") == 20


def test_interpreter_call_dispatch():
    prog = FBCProgram(name="call_prog", instructions=[
        FBCInstruction(op=Opcode.LOAD, args=["app", "spotify"]),
        FBCInstruction(op=Opcode.CALL, args=["open_app"], kwargs={"args": {"name": "$app"}, "into": "resp"}),
        FBCInstruction(op=Opcode.RETURN, args=["$resp"]),
    ])

    dispatcher = MagicMock(return_value="spotify_opened")
    interpreter = FVPUInterpreter(dispatch_fn=dispatcher)
    ctx = FVPUContext()

    res = interpreter.run(prog, ctx)
    assert res == "spotify_opened"
    dispatcher.assert_called_once_with("open_app", {"name": "spotify"})
    assert ctx.get("resp") == "spotify_opened"


def test_interpreter_retries_transient_r0_with_bounded_backoff():
    attempts = []
    delays = []

    def dispatch(tool, arguments, instruction, attempt):
        attempts.append((tool, attempt, instruction.kwargs.get("idempotency_key")))
        if attempt < 3:
            raise StepTransientExecutionError("temporary")
        return "recovered"

    call = FBCInstruction(
        op=Opcode.CALL,
        args=["lookup"],
        risk="R0",
        kwargs={
            "args": {},
            "into": "result",
            "idempotency_key": "lookup-1",
            "retry_policy": {
                "max_attempts": 3,
                "initial_backoff_seconds": 0.1,
                "backoff_multiplier": 2,
                "max_backoff_seconds": 0.15,
            },
        },
    )
    program = FBCProgram(name="retry", instructions=[
        call,
        FBCInstruction(op=Opcode.RETURN, args=["$result"]),
    ])
    interpreter = FVPUInterpreter(
        dispatch_fn=MagicMock(),
        dispatch_instruction_fn=dispatch,
        sleep_fn=delays.append,
    )

    assert interpreter.run(program, FVPUContext()) == "recovered"
    assert attempts == [
        ("lookup", 1, "lookup-1"),
        ("lookup", 2, "lookup-1"),
        ("lookup", 3, "lookup-1"),
    ]
    assert delays == [0.1, 0.15]


def test_interpreter_does_not_retry_permanent_or_unsafe_failures():
    permanent_attempts = []

    def permanent(tool, arguments, instruction, attempt):
        permanent_attempts.append(attempt)
        raise StepPermanentExecutionError("invalid request")

    unsafe_attempts = []

    def unsafe(tool, arguments, instruction, attempt):
        unsafe_attempts.append(attempt)
        raise StepTransientExecutionError("ambiguous mutation")

    policy = {"retry_policy": {"max_attempts": 3}}
    permanent_call = FBCInstruction(
        op=Opcode.CALL, args=["lookup"], risk="R0", kwargs=policy,
    )
    unsafe_call = FBCInstruction(
        op=Opcode.CALL, args=["open_app"], risk="R2", kwargs=policy,
    )

    with pytest.raises(FVPUError, match="permanently"):
        FVPUInterpreter(
            dispatch_fn=MagicMock(), dispatch_instruction_fn=permanent,
        ).run(FBCProgram(name="permanent", instructions=[permanent_call]), FVPUContext())
    with pytest.raises(FVPUError, match="exhausted 1 attempt"):
        FVPUInterpreter(
            dispatch_fn=MagicMock(), dispatch_instruction_fn=unsafe,
        ).run(FBCProgram(name="unsafe", instructions=[unsafe_call]), FVPUContext())

    assert permanent_attempts == [1]
    assert unsafe_attempts == [1]


def test_interpreter_if_branching():
    # Sequence:
    # 0: LOAD cond True
    # 1: IF cond goto="target"
    # 2: RETURN "skipped"
    # 3: RETURN "jumped" (label="target")
    prog = FBCProgram(name="branch_prog", instructions=[
        FBCInstruction(op=Opcode.LOAD, args=["cond", True]),
        FBCInstruction(op=Opcode.IF, args=["cond"], kwargs={"goto": "target"}),
        FBCInstruction(op=Opcode.RETURN, args=["skipped"]),
        FBCInstruction(op=Opcode.RETURN, args=["jumped"], label="target"),
    ])

    interpreter = FVPUInterpreter(dispatch_fn=MagicMock())
    res = interpreter.run(prog, FVPUContext())
    assert res == "jumped"


def test_interpreter_cancellation():
    prog = FBCProgram(name="cancel_prog", instructions=[
        FBCInstruction(op=Opcode.CANCEL, kwargs={"reason": "aborted"}),
    ])
    
    interpreter = FVPUInterpreter(dispatch_fn=MagicMock())
    with pytest.raises(FVPUCancelled, match="aborted"):
        interpreter.run(prog, FVPUContext())
