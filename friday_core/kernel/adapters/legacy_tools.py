"""friday_core/kernel/adapters/legacy_tools.py

LegacyToolAdapter — wraps the existing ToolRegistry.

This is Phase 1 integration: instead of replacing the ToolRegistry, we
create a thin adapter that the Executor calls. All 40+ existing tools
continue working unchanged. The adapter translates the Kernel's interface
into the ToolRegistry's interface.

Chain in shadow/enforce mode:
    Brain → Compiler → Policy → LegacyToolAdapter → existing tool implementation
"""
from __future__ import annotations

from typing import Any


class LegacyToolAdapter:
    """Thin wrapper around the existing ToolRegistry for kernel execution.

    The kernel does NOT hold a reference to ToolRegistry directly —
    it only holds this adapter. This decoupling allows future adapters
    (MCP, background_jobs, sandboxed) to be swapped in for specific tools.
    """

    def __init__(self, tool_registry: Any):
        """
        Args:
            tool_registry: Instance of backend.friday.tools.ToolRegistry
        """
        self._tools = tool_registry

    def schemas(self) -> list[dict]:
        """Return tool schemas (pass-through for Brain prompt construction)."""
        return self._tools.schemas()

    def call(self, name: str, arguments: dict) -> str:
        """Execute a tool by name with arguments.

        Args:
            name: Tool name (e.g. 'get_time', 'run_shell').
            arguments: Tool arguments dict.

        Returns:
            Result string from the tool.
        """
        return self._tools.call(name, arguments)

    def get_risk_level(self, name: str) -> str:
        """Return the risk level string (R0-R3) for a tool."""
        return self._tools.get_risk_level(name)

    def set_current_user_text(self, text: str) -> None:
        """Propagate current user text to ToolRegistry (needed for R2 verbal checks).

        Never clobbers with an empty value: Brain.respond() sets this on the
        registry at the top of every turn, and a kernel path arriving with an
        empty TurnContext must not erase it — that silently defeats the R2
        verbal-confirmation check.
        """
        if text:
            self._tools.current_user_text = text

    def get_current_user_text(self) -> str:
        """Read back the registry's current user text (fallback for empty contexts)."""
        return getattr(self._tools, "current_user_text", "") or ""

    def set_current_run_id(self, run_id: str) -> None:
        """Propagate current run/request ID to ToolRegistry (needed for cancellation registry)."""
        self._tools.current_run_id = run_id

