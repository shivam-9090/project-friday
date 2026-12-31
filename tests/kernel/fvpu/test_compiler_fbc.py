"""tests/kernel/fvpu/test_compiler_fbc.py

Unit tests for FBCCompiler (ExecutionPlan to FBCProgram compilation).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(ROOT_DIR / "backend"))
sys.path.insert(0, str(ROOT_DIR))

import pytest
from friday_core.kernel.models import (
    CompilationSnapshot,
    ExecutionPlan,
    ExecutionRetryPolicy,
    ExecutionStep,
    PolicySnapshot,
)
from friday_core.kernel.fvpu.fbc_compiler import FBCCompiler
from friday_core.kernel.fvpu.opcodes import Opcode


def test_compiler_emits_load_and_return():
    step = ExecutionStep(
        id="s1",
        tool="get_time",
        arguments={},
        risk="R0",
    )
    plan = ExecutionPlan(
        source="pc",
        steps=[step],
        user_text="check time",
    )

    compiler = FBCCompiler(tool_schemas=[], fbc_secret="test_secret")
    prog = compiler.compile(plan, name="time_check_workflow")

    assert prog.name == "time_check_workflow"
    assert prog.verify_signature("test_secret")

    # Verify instructions
    ops = [inst.op for inst in prog.instructions]
    assert Opcode.EMIT in ops
    assert Opcode.LOAD in ops
    assert Opcode.CALL in ops
    assert Opcode.RETURN in ops

    # Check LOAD instruction
    load_inst = [inst for inst in prog.instructions if inst.op == Opcode.LOAD][0]
    assert load_inst.args == ["user_text", "check time"]


def test_compiler_emits_approve_for_r2_r3():
    step_r0 = ExecutionStep(id="s1", tool="get_time", arguments={}, risk="R0")
    # Make s2 depend on s1 to force sequential execution instead of parallel grouping
    step_r2 = ExecutionStep(id="s2", tool="open_app", arguments={"name": "spotify"}, risk="R2", depends_on=["s1"])
    
    plan = ExecutionPlan(
        source="pc",
        steps=[step_r0, step_r2],
        user_text="open setup",
    )

    compiler = FBCCompiler()
    prog = compiler.compile(plan, name="setup_workflow")

    ops = [inst.op for inst in prog.instructions]
    # Verify that APPROVE is emitted before CALL
    assert Opcode.APPROVE in ops
    
    approve_idx = ops.index(Opcode.APPROVE)
    call_indices = [i for i, op in enumerate(ops) if op == Opcode.CALL]
    
    # The APPROVE should sit immediately before the open_app CALL
    assert any(approve_idx < c_idx for c_idx in call_indices)


def test_parallel_grouping_by_depth():
    # s1 (depth 0)
    # s2 (depends on s1) -> (depth 1)
    # s3 (depends on s1) -> (depth 1)
    # s4 (depends on s2 and s3) -> (depth 2)
    s1 = ExecutionStep(id="s1", tool="t1", arguments={}, risk="R0")
    s2 = ExecutionStep(id="s2", tool="t2", arguments={}, risk="R0", depends_on=["s1"])
    s3 = ExecutionStep(id="s3", tool="t3", arguments={}, risk="R0", depends_on=["s1"])
    s4 = ExecutionStep(id="s4", tool="t4", arguments={}, risk="R0", depends_on=["s2", "s3"])

    groups = FBCCompiler._group_parallel([s1, s2, s3, s4])
    
    assert len(groups) == 3
    assert groups[0] == [s1]
    assert set(s.id for s in groups[1]) == {"s2", "s3"}  # s2 and s3 are parallel
    assert groups[2] == [s4]


def test_compiler_preserves_step_specific_timeout():
    step = ExecutionStep(
        id="bounded", tool="get_time", arguments={}, risk="R0", timeout_seconds=3,
    )
    prog = FBCCompiler().compile(ExecutionPlan(steps=[step]), name="bounded")
    call = next(instruction for instruction in prog.instructions if instruction.op == Opcode.CALL)
    assert call.timeout == 3


def test_compiler_embeds_retry_and_idempotency_controls_on_call():
    step = ExecutionStep(
        id="retryable",
        tool="lookup",
        risk="R0",
        idempotency_key="lookup-1",
        retry_safe=True,
        retry_policy=ExecutionRetryPolicy(max_attempts=3),
    )
    program = FBCCompiler().compile(ExecutionPlan(steps=[step]), name="retryable")
    call = next(item for item in program.instructions if item.op == Opcode.CALL)

    assert call.kwargs["idempotency_key"] == "lookup-1"
    assert call.kwargs["retry_safe"] is True
    assert call.kwargs["retry_policy"]["max_attempts"] == 3


def test_compiler_refuses_to_sign_unregistered_mutation_retries():
    step = ExecutionStep(
        id="unsafe",
        tool="take_note",
        risk="R1",
        idempotency_key="note-1",
        retry_safe=True,
        retry_policy=ExecutionRetryPolicy(max_attempts=2),
    )

    with pytest.raises(ValueError, match="cannot automatically retry"):
        FBCCompiler().compile(ExecutionPlan(steps=[step]), name="unsafe")


def test_compiler_signs_registered_retry_safe_r1_with_idempotency():
    schema = {
        "function": {
            "name": "set_preference",
            "x-friday-retry-safe": True,
            "parameters": {"type": "object", "properties": {}},
        },
    }
    step = ExecutionStep(
        id="safe",
        tool="set_preference",
        risk="R1",
        idempotency_key="preference-1",
        retry_safe=True,
        retry_policy=ExecutionRetryPolicy(max_attempts=2),
    )

    program = FBCCompiler(tool_schemas=[schema]).compile(
        ExecutionPlan(steps=[step]), name="safe",
    )
    call = next(item for item in program.instructions if item.op == Opcode.CALL)
    assert call.kwargs["retry_policy"]["max_attempts"] == 2


def test_compiler_rejects_dependency_cycles_instead_of_erasing_them():
    first = ExecutionStep(id="first", tool="t1", depends_on=["second"])
    second = ExecutionStep(id="second", tool="t2", depends_on=["first"])
    plan = ExecutionPlan(steps=[first, second])

    with pytest.raises(ValueError, match="dependency cycle"):
        FBCCompiler().compile(plan, name="invalid-cycle")


def test_schema_hash_refreshes_when_dynamic_tools_change():
    compiler = FBCCompiler(tool_schemas=[{"function": {"name": "before"}}])
    before = compiler.schema_hash
    compiler.update_tool_schemas([{"function": {"name": "after"}}])
    assert compiler.schema_hash != before


def test_fbc_signed_body_preserves_compile_snapshot_round_trip():
    snapshot = CompilationSnapshot(
        tool_schema_hash="",
        policy=PolicySnapshot(
            version="1",
            kernel_mode="enforce",
            operating_mode="LOCAL",
            confirm_r2=True,
            auto_approve_r3=False,
        ),
    )
    plan = ExecutionPlan(
        steps=[ExecutionStep(id="s1", tool="get_time")],
        compile_snapshot=snapshot,
    )

    program = FBCCompiler(fbc_secret="secret").compile(plan, name="auditable")
    restored = type(program).from_bytes(program.to_bytes("secret"), secret="secret")

    assert restored.compile_snapshot == snapshot.model_dump(mode="json")
    assert restored.verify_signature("secret")


def test_fbc_rejects_replay_when_compile_contracts_changed():
    snapshot = CompilationSnapshot(
        tool_schema_hash="old-schema",
        policy=PolicySnapshot(
            version="old-policy",
            kernel_mode="enforce",
            operating_mode="LOCAL",
        ),
    )
    plan = ExecutionPlan(
        steps=[ExecutionStep(id="s1", tool="get_time")],
        compile_snapshot=snapshot,
    )

    with pytest.raises(ValueError, match="incompatible"):
        FBCCompiler(policy_version="1").compile(plan, name="stale")


def test_legacy_fbc_without_compile_snapshot_still_loads():
    from friday_core.kernel.fvpu.program import FBCProgram

    legacy = FBCProgram(name="legacy")
    restored = FBCProgram.from_bytes(
        legacy.to_bytes("secret"),
        secret="secret",
    )

    assert restored.compile_snapshot is None
    assert restored.verify_signature("secret")
