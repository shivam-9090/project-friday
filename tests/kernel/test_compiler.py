"""tests/kernel/test_compiler.py

Unit tests for the IntentCompiler.

Tests validate that the compiler:
- Accepts valid tool calls and produces correct ExecutionStep fields
- Rejects unknown tools
- Rejects missing required arguments
- Assigns correct risk level, device target and timeout
- Handles phone-source routing correctly (PC-only tools blocked)
- Validates dependency cycles in ExecutionPlan
- Parses JSON-string arguments from LLM output
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR / "backend"))
sys.path.insert(0, str(ROOT_DIR))

import pytest
from pydantic import ValidationError
from friday_core.kernel.compiler import IntentCompiler, CompilerError
from friday_core.kernel.models import TurnContext
from friday_core.kernel.registry import KernelRegistry


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_registry(tools: dict[str, dict], risk_map: dict[str, str] | None = None) -> KernelRegistry:
    """Build a KernelRegistry backed by a mock ToolRegistry."""
    mock_tr = MagicMock()

    # schemas() returns a list of OpenAI-style function-call dicts
    schemas = []
    for name, spec in tools.items():
        schemas.append({
            "function": {
                "name": name,
                "description": spec.get("description", ""),
                "parameters": {
                    "type": "object",
                    "properties": {arg: {"type": "string"} for arg in spec.get("args", [])},
                    "required": spec.get("required", []),
                },
            }
        })
    mock_tr.schemas.return_value = schemas

    def _risk(name):
        if risk_map and name in risk_map:
            return risk_map[name]
        return "R0"

    mock_tr.get_risk_level.side_effect = _risk
    return KernelRegistry(mock_tr)


TOOL_SPEC = {
    "get_time": {"args": [], "required": []},
    "open_app": {"args": ["app"], "required": ["app"]},
    "run_shell": {"args": ["command"], "required": ["command"]},
    "phone_call": {"args": ["contact"], "required": ["contact"]},
    "take_note": {"args": ["text"], "required": ["text"]},
    "web_search": {"args": ["query"], "required": ["query"]},
    "vision_describe": {"args": [], "required": []},
}

RISK_MAP = {
    "run_shell": "R3",
    "open_app": "R2",
    "phone_call": "R2",
    "take_note": "R1",
    "get_time": "R0",
    "web_search": "R0",
}


@pytest.fixture
def compiler():
    registry = _make_registry(TOOL_SPEC, RISK_MAP)
    return IntentCompiler(registry)


# ── Tests: Valid calls ────────────────────────────────────────────────────────

def test_compile_r0_tool(compiler):
    step = compiler.compile_step({"name": "get_time", "arguments": {}})
    assert step.tool == "get_time"
    assert step.risk == "R0"
    assert step.device == "any"
    assert step.timeout_seconds == 15
    assert step.retry_policy.max_attempts == 2
    assert step.retry_safe is True


def test_compile_r1_tool(compiler):
    step = compiler.compile_step({"name": "take_note", "arguments": {"text": "hello"}})
    assert step.risk == "R1"
    assert step.timeout_seconds == 30
    assert step.retry_policy.max_attempts == 1


def test_compile_r2_tool_pc(compiler):
    step = compiler.compile_step({"name": "open_app", "arguments": {"app": "spotify"}})
    assert step.risk == "R2"
    assert step.device == "pc"   # open_app is PC-only
    assert step.timeout_seconds == 60


def test_compile_r3_tool(compiler):
    step = compiler.compile_step({"name": "run_shell", "arguments": {"command": "ls"}})
    assert step.risk == "R3"
    assert step.device == "pc"
    assert step.timeout_seconds == 120


def test_compile_phone_tool(compiler):
    step = compiler.compile_step({"name": "phone_call", "arguments": {"contact": "Varun"}})
    assert step.device == "phone"


def test_step_gets_unique_id(compiler):
    s1 = compiler.compile_step({"name": "get_time", "arguments": {}})
    s2 = compiler.compile_step({"name": "get_time", "arguments": {}})
    assert s1.id != s2.id


def test_json_string_arguments_parsed(compiler):
    """LLM sometimes returns arguments as a JSON string instead of a dict."""
    step = compiler.compile_step({"name": "take_note", "arguments": '{"text": "buy milk"}'})
    assert step.arguments == {"text": "buy milk"}


def test_malformed_json_arguments_are_rejected(compiler):
    with pytest.raises(CompilerError, match="not valid JSON"):
        compiler.compile_step({"name": "get_time", "arguments": "{"})


def test_non_object_arguments_are_rejected(compiler):
    with pytest.raises(CompilerError, match="must be a JSON object"):
        compiler.compile_step({"name": "get_time", "arguments": []})


def test_complete_json_schema_is_enforced():
    registry = _make_registry({"set_volume": {"args": ["level"], "required": ["level"]}})
    schema = registry._registry.schemas.return_value[0]
    schema["function"]["parameters"]["properties"]["level"] = {
        "type": "integer", "minimum": 0, "maximum": 100,
    }
    compiler = IntentCompiler(registry)

    with pytest.raises(CompilerError, match="invalid arguments"):
        compiler.compile_step({"name": "set_volume", "arguments": {"level": "loud"}})
    with pytest.raises(CompilerError, match="greater than the maximum"):
        compiler.compile_step({"name": "set_volume", "arguments": {"level": 101}})

    assert compiler.compile_step(
        {"name": "set_volume", "arguments": {"level": 50}}
    ).arguments == {"level": 50}


def test_missing_json_schema_dialect_is_normalized_in_compile_evidence():
    registry = _make_registry({"lookup": {"args": [], "required": []}})
    plan = IntentCompiler(registry).compile_plan(
        [{"name": "lookup", "arguments": {}}],
        TurnContext(source="pc"),
    )

    assert plan.compile_snapshot.capabilities[0].argument_schema["$schema"] == (
        "https://json-schema.org/draft/2020-12/schema"
    )


def test_explicit_unsupported_json_schema_dialect_is_rejected():
    registry = _make_registry({"lookup": {"args": [], "required": []}})
    registry._registry.schemas.return_value[0]["function"]["parameters"]["$schema"] = (
        "http://json-schema.org/draft-07/schema#"
    )

    with pytest.raises(CompilerError, match="unsupported JSON-Schema dialect"):
        IntentCompiler(registry).compile_step({"name": "lookup", "arguments": {}})


def test_unknown_json_schema_format_is_rejected_recursively():
    registry = _make_registry({"lookup": {"args": ["value"], "required": ["value"]}})
    registry._registry.schemas.return_value[0]["function"]["parameters"]["properties"]["value"] = {
        "type": "string",
        "format": "provider-specific-id",
    }

    with pytest.raises(CompilerError, match="unsupported JSON-Schema format"):
        IntentCompiler(registry).compile_step({
            "name": "lookup",
            "arguments": {"value": "anything"},
        })


def test_supported_json_schema_format_is_enforced():
    registry = _make_registry({"lookup": {"args": ["value"], "required": ["value"]}})
    registry._registry.schemas.return_value[0]["function"]["parameters"]["properties"]["value"] = {
        "type": "string",
        "format": "uuid",
    }
    compiler = IntentCompiler(registry)

    with pytest.raises(CompilerError, match="is not a 'uuid'"):
        compiler.compile_step({"name": "lookup", "arguments": {"value": "not-a-uuid"}})

    step = compiler.compile_step({
        "name": "lookup",
        "arguments": {"value": "12345678-1234-5678-1234-567812345678"},
    })
    assert step.arguments["value"] == "12345678-1234-5678-1234-567812345678"


def test_confirmation_metadata_is_allowed_with_closed_provider_schema():
    registry = _make_registry({"open_app": {"args": ["app"], "required": ["app"]}}, {"open_app": "R2"})
    schema = registry._registry.schemas.return_value[0]["function"]["parameters"]
    schema["additionalProperties"] = False
    compiler = IntentCompiler(registry)

    step = compiler.compile_step({
        "name": "open_app",
        "arguments": {"app": "spotify", "confirmation_id": "approved-id"},
    })
    assert step.arguments["confirmation_id"] == "approved-id"


def test_compile_propagates_idempotency_and_bounded_retry_policy():
    registry = _make_registry({"lookup": {"args": [], "required": []}})
    step = IntentCompiler(registry).compile_step({
        "name": "lookup",
        "arguments": {},
        "idempotency_key": "lookup-42",
        "retry_policy": {
            "max_attempts": 3,
            "initial_backoff_seconds": 0.2,
            "backoff_multiplier": 2,
            "max_backoff_seconds": 0.5,
        },
    })

    assert step.idempotency_key == "lookup-42"
    assert step.retry_policy.max_attempts == 3
    assert step.retry_policy.max_backoff_seconds == 0.5


def test_retryable_mutation_requires_registry_opt_in_and_idempotency_key():
    registry = _make_registry(
        {"take_note": {"args": ["text"], "required": ["text"]}},
        {"take_note": "R1"},
    )
    call = {
        "name": "take_note",
        "arguments": {"text": "hello"},
        "retry_policy": {"max_attempts": 2},
    }
    with pytest.raises(CompilerError, match="not registered as retry-safe"):
        IntentCompiler(registry).compile_step(call)

    registry._registry.schemas.return_value[0]["function"]["x-friday-retry-safe"] = True
    registry.invalidate_cache()
    with pytest.raises(CompilerError, match="requires an idempotency_key"):
        IntentCompiler(registry).compile_step(call)

    call["idempotency_key"] = "note-42"
    step = IntentCompiler(registry).compile_step(call)
    assert step.retry_safe is True
    assert step.retry_policy.max_attempts == 2


def test_retry_policy_and_idempotency_bounds_fail_closed(compiler):
    with pytest.raises(CompilerError, match="invalid retry_policy"):
        compiler.compile_step({
            "name": "get_time",
            "retry_policy": {"max_attempts": 4},
        })
    with pytest.raises(CompilerError, match="at most 128"):
        compiler.compile_step({
            "name": "get_time",
            "idempotency_key": "x" * 129,
        })


# ── Tests: Error cases ────────────────────────────────────────────────────────

def test_unknown_tool_raises(compiler):
    with pytest.raises(CompilerError, match="Unknown tool"):
        compiler.compile_step({"name": "nonexistent_tool", "arguments": {}})


def test_missing_required_arg_raises(compiler):
    with pytest.raises(CompilerError, match="missing required"):
        compiler.compile_step({"name": "take_note", "arguments": {}})


def test_missing_name_raises(compiler):
    with pytest.raises(CompilerError, match="missing a 'name'"):
        compiler.compile_step({"arguments": {}})


def test_phone_cannot_run_pc_only_tool(compiler):
    with pytest.raises(CompilerError, match="PC-only"):
        compiler.compile_step(
            {"name": "open_app", "arguments": {"app": "spotify"}},
            source="phone_voice"
        )


def test_phone_voice_cannot_run_shell(compiler):
    with pytest.raises(CompilerError, match="PC-only"):
        compiler.compile_step(
            {"name": "run_shell", "arguments": {"command": "ls"}},
            source="phone"
        )


# ── Tests: Full plan compilation ──────────────────────────────────────────────

def test_compile_plan_basic(compiler):
    ctx = TurnContext(source="pc", user_text="run tests")
    calls = [
        {"name": "get_time", "arguments": {}},
        {"name": "take_note", "arguments": {"text": "checked time"}},
    ]
    plan = compiler.compile_plan(calls, ctx)
    assert len(plan.steps) == 2
    assert plan.source == "pc"


def test_compile_plan_captures_immutable_capability_and_policy_evidence():
    registry = _make_registry(
        {"take_note": {"args": ["text"], "required": ["text"]}},
        {"take_note": "R1"},
    )
    compiler = IntentCompiler(
        registry,
        policy_version="policy-7",
        confirm_r2=False,
        auto_approve_r3=True,
    )

    plan = compiler.compile_plan(
        [{"name": "take_note", "arguments": {"text": "hello"}}],
        TurnContext(source="pc"),
        kernel_mode="enforce",
        operating_mode="LOCAL",
    )

    snapshot = plan.compile_snapshot
    assert snapshot is not None
    assert snapshot.tool_schema_hash == registry.schema_hash
    assert snapshot.policy.model_dump() == {
        "version": "policy-7",
        "kernel_mode": "enforce",
        "operating_mode": "LOCAL",
        "confirm_r2": False,
        "auto_approve_r3": True,
    }
    capability = snapshot.capabilities[0]
    assert capability.tool == "take_note"
    assert capability.argument_schema["required"] == ["text"]
    assert capability.risk == "R1"
    assert capability.timeout_seconds == 30

    # Registry changes cannot mutate evidence already attached to the plan.
    old_schema_json = capability.argument_schema_json
    registry._registry.schemas.return_value[0]["function"]["parameters"]["required"] = []
    registry.invalidate_cache()
    assert capability.argument_schema_json == old_schema_json

    with pytest.raises(ValidationError, match="frozen"):
        snapshot.policy.kernel_mode = "shadow"


def test_compile_snapshot_includes_kernel_confirmation_schema():
    registry = _make_registry(
        {"open_app": {"args": ["app"], "required": ["app"]}},
        {"open_app": "R2"},
    )
    registry._registry.schemas.return_value[0]["function"]["parameters"][
        "additionalProperties"
    ] = False

    plan = IntentCompiler(registry).compile_plan([{
        "name": "open_app",
        "arguments": {"app": "spotify", "confirmation_id": "approved-id"},
    }], TurnContext(source="pc"))

    capability = plan.compile_snapshot.capabilities[0]
    assert capability.argument_schema["properties"]["confirmation_id"] == {
        "type": "string",
        "minLength": 1,
    }


def test_compile_snapshot_captures_each_step_effective_schema():
    registry = _make_registry(
        {"open_app": {"args": ["app"], "required": ["app"]}},
        {"open_app": "R2"},
    )
    registry._registry.schemas.return_value[0]["function"]["parameters"][
        "additionalProperties"
    ] = False

    plan = IntentCompiler(registry).compile_plan([
        {"id": "ask", "name": "open_app", "arguments": {"app": "spotify"}},
        {
            "id": "approved",
            "name": "open_app",
            "arguments": {"app": "spotify", "confirmation_id": "approved-id"},
        },
    ], TurnContext(source="pc"))

    first, second = plan.compile_snapshot.capabilities
    assert first.step_id == "ask"
    assert "confirmation_id" not in first.argument_schema["properties"]
    assert second.step_id == "approved"
    assert "confirmation_id" in second.argument_schema["properties"]


def test_compile_plan_preserves_explicit_ids_for_dependencies(compiler):
    ctx = TurnContext(source="pc")
    plan = compiler.compile_plan([
        {"id": "inspect", "name": "get_time", "arguments": {}},
        {
            "id": "record",
            "name": "take_note",
            "arguments": {"text": "done"},
            "depends_on": ["inspect"],
        },
    ], ctx)

    assert [step.id for step in plan.topo_sorted()] == ["inspect", "record"]


def test_compile_plan_rejects_empty_call_list(compiler):
    with pytest.raises(CompilerError, match="at least one"):
        compiler.compile_plan([], TurnContext(source="pc"))


def test_compile_plan_rejects_non_object_call(compiler):
    with pytest.raises(CompilerError, match="must be an object"):
        compiler.compile_plan(["get_time"], TurnContext(source="pc"))


def test_invalid_risk_metadata_is_rejected():
    compiler = IntentCompiler(_make_registry({"get_time": {"args": [], "required": []}}, {"get_time": "R9"}))
    with pytest.raises(CompilerError, match="invalid risk level"):
        compiler.compile_step({"name": "get_time", "arguments": {}})


def test_compile_plan_topo_order(compiler):
    """Steps with depends_on are returned in correct topological order."""
    # compile step_a first so we have its real auto-generated ID
    step_a = compiler.compile_step({"name": "get_time", "arguments": {}}, step_id="step_a")

    # manually build a plan with explicit depends_on using the real step ID
    from friday_core.kernel.models import ExecutionPlan, ExecutionStep
    step_b = ExecutionStep(
        id="step_b",
        tool="take_note",
        arguments={"text": "x"},
        depends_on=["step_a"],
        risk="R1",
    )
    plan = ExecutionPlan(source="pc", steps=[step_a, step_b])
    ordered = plan.topo_sorted()
    assert len(ordered) == 2
    assert ordered[0].id == "step_a"
    assert ordered[1].id == "step_b"
