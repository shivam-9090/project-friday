"""Concurrency regressions for MCP schema refresh and active FastPath reads."""
from __future__ import annotations

import threading
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR / "backend"))
sys.path.insert(0, str(ROOT_DIR))

from friday.tools import ToolRegistry
from friday_core.kernel.compiler import CompilerError, IntentCompiler
from friday_core.kernel.fvpu.opcodes import FBCInstruction, Opcode
from friday_core.kernel.fvpu.program import FBCProgram
from friday_core.kernel.modes import OperatingMode
from friday_core.kernel.registry import KernelRegistry
from friday_core.kernel.runtime import ExecutionKernel


def _schema(name: str, required: str) -> dict:
    return {
        "function": {
            "name": name,
            "description": name,
            "parameters": {
                "type": "object",
                "properties": {required: {"type": "string"}},
                "required": [required],
                "additionalProperties": False,
            },
        }
    }


class _DynamicTools:
    def __init__(self) -> None:
        self.current = [_schema("dynamic", "old_arg")]
        self.risk_entered = threading.Event()
        self.release_risk = threading.Event()
        self.block_risk = True

    def schemas(self):
        return list(self.current)

    def get_risk_level(self, name):
        if self.block_risk:
            self.risk_entered.set()
            assert self.release_risk.wait(timeout=2)
        return "R0"


def test_compiler_pins_one_registry_generation_during_refresh():
    tools = _DynamicTools()
    registry = KernelRegistry(tools)
    compiler = IntentCompiler(registry)
    outcomes: list[object] = []

    def compile_old_generation() -> None:
        try:
            outcomes.append(compiler.compile_step({
                "name": "dynamic",
                "arguments": {"old_arg": "value"},
            }))
        except Exception as exc:  # noqa: BLE001
            outcomes.append(exc)

    compile_thread = threading.Thread(target=compile_old_generation)
    compile_thread.start()
    assert tools.risk_entered.wait(timeout=2)

    refresh_finished = threading.Event()

    def refresh() -> None:
        tools.current = [_schema("dynamic", "new_arg")]
        registry.invalidate_cache()
        refresh_finished.set()

    refresh_thread = threading.Thread(target=refresh)
    refresh_thread.start()
    assert not refresh_finished.wait(timeout=0.05)

    tools.release_risk.set()
    compile_thread.join(timeout=2)
    refresh_thread.join(timeout=2)
    assert not compile_thread.is_alive()
    assert not refresh_thread.is_alive()
    assert len(outcomes) == 1
    assert not isinstance(outcomes[0], Exception)

    tools.block_risk = False
    with pytest.raises(CompilerError, match="required"):
        compiler.compile_step({
            "name": "dynamic",
            "arguments": {"old_arg": "value"},
        })
    assert compiler.compile_step({
        "name": "dynamic",
        "arguments": {"new_arg": "value"},
    }).arguments == {"new_arg": "value"}


class _FakeMCP:
    def __init__(self, tools: list[dict]) -> None:
        self._tools = tools
        self._callbacks = []

    def tools_snapshot(self) -> list[dict]:
        return list(self._tools)

    def add_tools_changed_callback(self, callback) -> None:
        self._callbacks.append(callback)

    def publish(self, tools: list[dict]) -> None:
        self._tools = list(tools)
        for callback in tuple(self._callbacks):
            callback()


def _mcp_tool(name: str) -> dict:
    return {
        "server": "demo",
        "name": name,
        "description": name,
        "schema": {"type": "object", "properties": {}},
    }


def test_mcp_publication_rebuilds_tool_registry_and_notifies_kernel(tmp_path):
    mcp = _FakeMCP([_mcp_tool("before")])
    cfg = SimpleNamespace(
        _root=str(tmp_path),
        tools=SimpleNamespace(sandbox_dir=str(tmp_path)),
    )
    tools = ToolRegistry(cfg, mcp=mcp)
    notifications: list[set[str]] = []
    tools.add_schema_change_callback(
        lambda: notifications.append({
            schema["function"]["name"] for schema in tools.schemas()
        })
    )

    assert "before" in {schema["function"]["name"] for schema in tools.schemas()}
    mcp.publish([_mcp_tool("after")])

    names = {schema["function"]["name"] for schema in tools.schemas()}
    assert "before" not in names
    assert "after" in names
    assert notifications[-1] == names


def test_mcp_registration_normalizes_dialect_and_excludes_unsupported_schema(tmp_path):
    valid = _mcp_tool("valid")
    invalid = _mcp_tool("invalid")
    invalid["schema"]["properties"]["value"] = {
        "type": "string",
        "format": "provider-specific-id",
    }
    mcp = _FakeMCP([valid, invalid])
    cfg = SimpleNamespace(
        _root=str(tmp_path),
        tools=SimpleNamespace(sandbox_dir=str(tmp_path)),
    )

    tools = ToolRegistry(cfg, mcp=mcp)
    schemas = {
        schema["function"]["name"]: schema["function"]["parameters"]
        for schema in tools.schemas()
    }

    assert schemas["valid"]["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert "invalid" not in schemas
    assert "unsupported JSON-Schema format" in tools.schema_rejections()["demo:invalid"]


def test_fastpath_lookup_and_schema_refresh_are_one_atomic_generation(monkeypatch):
    kernel = object.__new__(ExecutionKernel)
    kernel._schema_state_lock = threading.RLock()
    kernel._fvpu_mode = "shadow"
    kernel._fastpath_matcher = SimpleNamespace(
        match=lambda text: ("workflow", {}),
    )
    kernel.modes = SimpleNamespace(get_mode=lambda: OperatingMode.LOCAL)

    lookup_entered = threading.Event()
    release_lookup = threading.Event()
    refreshed = threading.Event()
    order: list[str] = []
    program = FBCProgram(name="workflow", tool_schema_hash="old", policy_version="p")
    program.add(FBCInstruction(op=Opcode.RETURN, args=["done"]))

    class BlockingCache:
        def get(self, name):
            order.append("lookup-start")
            lookup_entered.set()
            assert release_lookup.wait(timeout=2)
            order.append("lookup-end")
            return program

        def set_compatibility(self, schema_hash, policy_version):
            order.append(f"compatibility:{schema_hash}:{policy_version}")

    class Compiler:
        schema_hash = "new"
        policy_version = "p"

        def update_tool_schemas(self, schemas):
            order.append("compiler-refresh")

    class Registry:
        def invalidate_cache(self):
            order.append("registry-refresh")
            refreshed.set()

        def known_tools(self):
            return {"new_tool"}

    old_verifier = SimpleNamespace(
        verify_or_raise=lambda candidate: order.append("verify-old"),
    )
    new_verifier = MagicMock()
    monkeypatch.setattr(
        "friday_core.kernel.runtime.FBCVerifier",
        lambda known_tools: new_verifier,
    )
    kernel._fastpath_cache = BlockingCache()
    kernel._fbc_compiler = Compiler()
    kernel._registry = Registry()
    kernel._verifier = old_verifier
    kernel.schemas = lambda: [_schema("new_tool", "value")]

    failures: list[BaseException] = []

    def lookup() -> None:
        try:
            kernel.execute_fastpath_sync("run workflow", "pc")
        except BaseException as exc:  # noqa: BLE001
            failures.append(exc)

    def refresh() -> None:
        try:
            kernel.invalidate_schema_cache()
        except BaseException as exc:  # noqa: BLE001
            failures.append(exc)

    lookup_thread = threading.Thread(target=lookup)
    lookup_thread.start()
    assert lookup_entered.wait(timeout=2)
    refresh_thread = threading.Thread(target=refresh)
    refresh_thread.start()

    assert not refreshed.wait(timeout=0.05)
    release_lookup.set()
    lookup_thread.join(timeout=2)
    refresh_thread.join(timeout=2)

    assert not failures
    assert not lookup_thread.is_alive()
    assert not refresh_thread.is_alive()
    assert order.index("verify-old") < order.index("registry-refresh")
    assert kernel._verifier is new_verifier
