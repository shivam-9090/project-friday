"""Regression coverage for persisted Kernel compile evidence."""
from __future__ import annotations

from friday_core.kernel.models import (
    CompilationSnapshot,
    ExecutionPlan,
    ExecutionStep,
    PolicySnapshot,
)
from friday_core.kernel.runtime import ExecutionKernel


def test_execution_run_evidence_is_json_native_full_plan():
    snapshot = CompilationSnapshot(
        tool_schema_hash="schema-1",
        policy=PolicySnapshot(
            version="policy-1",
            kernel_mode="enforce",
            operating_mode="LOCAL",
            confirm_r2=True,
            auto_approve_r3=False,
        ),
    )
    plan = ExecutionPlan(
        steps=[ExecutionStep(tool="take_note", risk="R1")],
        compile_snapshot=snapshot,
    )

    evidence = ExecutionKernel._compile_evidence(plan)

    assert isinstance(evidence, dict)
    assert evidence["steps"][0]["tool"] == "take_note"
    assert evidence["compile_snapshot"]["tool_schema_hash"] == "schema-1"
    assert evidence["compile_snapshot"]["policy"]["operating_mode"] == "LOCAL"
