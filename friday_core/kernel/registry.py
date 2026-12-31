"""friday_core/kernel/registry.py

Typed view of the existing ToolRegistry.

The kernel needs to inspect tool schemas for:
- Compiler validation (does the tool exist? are arguments valid?)
- Policy assignment (what risk level?)
- Device routing (is this a PC-only or phone-only tool?)

This module reads from the existing ToolRegistry without copying tool
implementations. It is a read-only metadata cache used by the Compiler.
"""
from __future__ import annotations

import hashlib
import json
import threading
from contextlib import contextmanager
from typing import Any

# PC-only tools: these cannot be executed from phone_voice / phone sources
PC_ONLY_TOOLS: frozenset[str] = frozenset({
    "run_shell",
    "open_app",
    "open_url",
    "youtube_play",
    "focus_window",
    "start_focus",
    "stop_focus",
    "vision_describe",
    "vision_read_screen",
})

# Phone-only tools: only valid when source is phone or phone_voice
PHONE_ONLY_TOOLS: frozenset[str] = frozenset({
    "phone_call",
    "phone_text",
    "phone_open_app",
    "phone_open_url",
    "phone_uninstall",
})

# Background tools: should be routed to arq, not inline execution
BACKGROUND_TOOLS: frozenset[str] = frozenset({
    "research_topic",
    "learn_about",
    "remember_to_learn",
    "deep_code_review",
})


def hash_tool_schemas(schemas: list[dict]) -> str:
    """Return an order-independent fingerprint for registered tool schemas."""
    if not schemas:
        return ""
    ordered = sorted(
        schemas,
        key=lambda schema: schema.get("function", {}).get("name", ""),
    )
    raw = json.dumps(
        ordered,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode()
    return hashlib.sha256(raw).hexdigest()[:16]


class KernelRegistry:
    """Typed metadata view of the ToolRegistry.

    Wraps the existing ToolRegistry for read-only schema access.
    Does not hold any callable references — those stay in ToolRegistry.
    """

    def __init__(self, tool_registry: Any):
        """
        Args:
            tool_registry: An instance of backend.friday.tools.ToolRegistry
        """
        self._registry = tool_registry
        self._schema_cache: dict[str, dict] | None = None
        self._schema_lock = threading.RLock()

    def _schemas(self) -> dict[str, dict]:
        """Cache the tool schemas keyed by tool name."""
        with self._schema_lock:
            if self._schema_cache is None:
                self._schema_cache = {
                    s["function"]["name"]: s
                    for s in self._registry.schemas()
                    if "function" in s and "name" in s["function"]
                }
            return self._schema_cache

    @contextmanager
    def schema_read_lock(self):
        """Pin one schema generation across a complete compiler operation."""
        with self._schema_lock:
            yield

    def invalidate_cache(self) -> None:
        """Force schema refresh (call after MCP reconnection)."""
        with self._schema_lock:
            self._schema_cache = None

    def known_tools(self) -> set[str]:
        return set(self._schemas().keys())

    @property
    def schema_hash(self) -> str:
        """Fingerprint of the exact registry schema generation in use."""
        return hash_tool_schemas(list(self._schemas().values()))

    def get_schema(self, name: str) -> dict | None:
        return self._schemas().get(name)

    def get_risk_level(self, name: str) -> str:
        return self._registry.get_risk_level(name)

    def is_pc_only(self, name: str) -> bool:
        return name in PC_ONLY_TOOLS

    def is_phone_only(self, name: str) -> bool:
        return name in PHONE_ONLY_TOOLS

    def is_background(self, name: str) -> bool:
        return name in BACKGROUND_TOOLS

    def is_retry_safe(self, name: str) -> bool:
        """Whether ambiguous failures may safely be executed again.

        This is deliberately opt-in for mutations. Read-only R0 tools are
        handled by the compiler independently of this provider declaration.
        """
        schema = self.get_schema(name) or {}
        function = schema.get("function", {})
        return bool(
            schema.get("x-friday-retry-safe") is True
            or function.get("x-friday-retry-safe") is True
        )

    def required_args(self, name: str) -> list[str]:
        """Returns the list of required argument names for a tool."""
        schema = self.get_schema(name)
        if not schema:
            return []
        props = schema.get("function", {}).get("parameters", {})
        return props.get("required", [])

    def argument_schema(self, name: str) -> dict[str, Any]:
        """Return the complete JSON Schema used to validate tool arguments."""
        schema = self.get_schema(name)
        if not schema:
            return {"type": "object", "properties": {}}
        parameters = schema.get("function", {}).get("parameters", {})
        return parameters if isinstance(parameters, dict) else {}

    def arg_properties(self, name: str) -> dict[str, dict]:
        """Returns the JSON schema properties dict for tool arguments."""
        schema = self.get_schema(name)
        if not schema:
            return {}
        return schema.get("function", {}).get("parameters", {}).get("properties", {})
