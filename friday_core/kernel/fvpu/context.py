"""friday_core/kernel/fvpu/context.py

FVPU virtual memory — four logical areas the interpreter reads/writes during
program execution.

Memory layout (from byte.code.md):
    CONSTANTS   Compiled-in values from the .fbc program
    INPUTS      User/device parameters for this specific invocation
    CONTEXT     Conversation state + device/session info
    RESULTS     Outputs produced by CALL / STORE instructions

Secrets are never stored by value. Secret references (SECRET_REF "github_token")
are stored as opaque handles; the kernel resolves them at CALL time via the
ToolRegistry without exposing the raw value to the FVPU.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# ── Secret reference sentinel ──────────────────────────────────────────────────

@dataclass(frozen=True)
class SecretRef:
    """An opaque reference to a secret. Never stores the actual value.

    Usage in bytecode:
        LOAD github_token SECRET_REF("github_token")

    The kernel resolves it at CALL time from the secure store.
    """
    name: str

    def __repr__(self):
        return f"SECRET_REF({self.name!r})"


# ── FVPU Virtual Memory ────────────────────────────────────────────────────────

@dataclass
class FVPUContext:
    """The four-region virtual memory space for one FVPU program execution.

    Each FBCProgram execution gets its own context. Contexts are not shared
    between concurrent programs. The interpreter reads and writes here.

    Attributes:
        constants:    Values compiled into the .fbc file (read-only after load).
        inputs:       Per-invocation values supplied by the caller (user params,
                      detected project name, conversation_id, etc.).
        context:      Live session state (device type, source channel, user mode,
                      conversation history reference).
        results:      Register-keyed outputs from CALL / STORE instructions.
        _cancelled:   Internal cancellation flag — set by CANCEL opcode or
                      by the interrupt controller.
    """
    constants: dict[str, Any] = field(default_factory=dict)
    inputs: dict[str, Any] = field(default_factory=dict)
    context: dict[str, Any] = field(default_factory=dict)
    results: dict[str, Any] = field(default_factory=dict)
    _cancelled: bool = False

    # ── Register access ───────────────────────────────────────────────────

    def get(self, name: str, default: Any = None) -> Any:
        """Read a value from any memory region, priority: results → inputs → constants → context."""
        for store in (self.results, self.inputs, self.constants, self.context):
            if name in store:
                return store[name]
        return default

    def set_result(self, name: str, value: Any) -> None:
        """Write a CALL/STORE output into the results region."""
        self.results[name] = value

    def set_input(self, name: str, value: Any) -> None:
        """Write a runtime input value."""
        self.inputs[name] = value

    def resolve(self, value: Any) -> Any:
        """Resolve a value that may be a register reference ($name) or literal.

        Register references start with '$'. For example:
            "$project"  → looks up 'project' in all memory regions
            "vscode"    → returned as-is
        """
        if isinstance(value, str) and value.startswith("$"):
            ref = value[1:]
            return self.get(ref, value)  # fall back to raw string if not found
        if isinstance(value, SecretRef):
            # Return the ref itself — kernel resolves at dispatch time
            return value
        return value

    def resolve_kwargs(self, kwargs: dict) -> dict:
        """Resolve all register references in a kwargs dict."""
        return {k: self.resolve(v) for k, v in kwargs.items()}

    # ── Cancellation ──────────────────────────────────────────────────────

    def cancel(self) -> None:
        """Signal cancellation to the interpreter."""
        self._cancelled = True

    @property
    def is_cancelled(self) -> bool:
        return self._cancelled

    # ── Context helpers ───────────────────────────────────────────────────

    @classmethod
    def from_invocation(
        cls,
        constants: dict | None = None,
        inputs: dict | None = None,
        source: str = "pc",
        conversation_id: str | None = None,
        user_mode: str = "LOCAL",
    ) -> "FVPUContext":
        """Build a context for one program invocation."""
        ctx = cls(
            constants=dict(constants or {}),
            inputs=dict(inputs or {}),
            context={
                "source": source,
                "conversation_id": conversation_id,
                "user_mode": user_mode,
            },
        )
        return ctx

    def snapshot(self) -> dict:
        """Return a serializable snapshot for durable checkpoint storage."""
        return {
            "constants": self.constants,
            "inputs": self.inputs,
            "context": self.context,
            "results": {
                k: v for k, v in self.results.items()
                if not isinstance(v, SecretRef)  # never checkpoint secrets
            },
            "cancelled": self._cancelled,
        }

    @classmethod
    def from_snapshot(cls, snap: dict) -> "FVPUContext":
        """Restore a context from a checkpoint snapshot."""
        ctx = cls(
            constants=snap.get("constants", {}),
            inputs=snap.get("inputs", {}),
            context=snap.get("context", {}),
            results=snap.get("results", {}),
            _cancelled=snap.get("cancelled", False),
        )
        return ctx
