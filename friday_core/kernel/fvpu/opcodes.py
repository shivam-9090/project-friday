"""friday_core/kernel/fvpu/opcodes.py

FVPU instruction set — the 13 safe operations the virtual processor understands.

Every Friday workflow is compiled into sequences of these instructions.
The FVPU cannot execute arbitrary machine code or call Python directly —
all side effects must go through registered tool adapters.

Instruction set (from byte.code.md):
    LOAD        Load a constant or input value into a named register
    GET_CONTEXT Read a value from the session/device context
    VALIDATE    Validate a register value (type, range, required)
    CALL        Execute one registered tool and store the result
    PARALLEL    Execute a group of independent CALL instructions concurrently
    IF          Conditional branch to a label
    WAIT        Wait for an external event or time duration
    RETRY       Retry a previous CALL on recoverable failure
    APPROVE     Pause and request explicit user approval (R2/R3 gate)
    EMIT        Publish a UI/voice/event-bus event
    STORE       Persist a result to the execution context
    RETURN      Finish the program and emit the final result string
    CANCEL      Immediately stop all execution in this program
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Opcode(str, Enum):
    """All valid FVPU opcodes. Programs containing any other opcode are rejected
    by the verifier before execution begins."""

    LOAD        = "LOAD"
    GET_CONTEXT = "GET_CONTEXT"
    VALIDATE    = "VALIDATE"
    CALL        = "CALL"
    PARALLEL    = "PARALLEL"
    IF          = "IF"
    WAIT        = "WAIT"
    RETRY       = "RETRY"
    APPROVE     = "APPROVE"
    EMIT        = "EMIT"
    STORE       = "STORE"
    RETURN      = "RETURN"
    CANCEL      = "CANCEL"


# ── Risk classification per opcode ────────────────────────────────────────────

# Opcodes that produce side effects outside the FVPU boundary
SIDE_EFFECT_OPCODES: frozenset[Opcode] = frozenset({
    Opcode.CALL,
    Opcode.PARALLEL,
    Opcode.EMIT,
    Opcode.STORE,
    Opcode.APPROVE,
})

# Opcodes that modify execution state and require special handling
CONTROL_FLOW_OPCODES: frozenset[Opcode] = frozenset({
    Opcode.IF,
    Opcode.WAIT,
    Opcode.RETRY,
    Opcode.RETURN,
    Opcode.CANCEL,
})

# Opcodes that are always safe (read-only, no side effects)
SAFE_OPCODES: frozenset[Opcode] = frozenset({
    Opcode.LOAD,
    Opcode.GET_CONTEXT,
    Opcode.VALIDATE,
})


# ── Instruction dataclass ──────────────────────────────────────────────────────

@dataclass
class FBCInstruction:
    """One instruction in an FBC program.

    Fields mirror the structure stored in MessagePack:
        op      — the opcode string (validated against Opcode enum)
        args    — positional arguments (tool name, register name, etc.)
        kwargs  — keyword arguments (tool arguments, condition, timeout, etc.)
        label   — optional jump target label (for IF/RETRY)
        step_id — original kernel step ID (for idempotency and tracing)
        timeout — wall-clock timeout for CALL/PARALLEL in seconds
        risk    — risk level string R0-R3 (set by compiler)
    """
    op: Opcode
    args: list[Any] = field(default_factory=list)
    kwargs: dict[str, Any] = field(default_factory=dict)
    label: str | None = None
    step_id: str | None = None
    timeout: int = 30
    risk: str = "R0"

    def __post_init__(self):
        # Normalize op to Opcode enum
        if isinstance(self.op, str):
            try:
                self.op = Opcode(self.op.upper())
            except ValueError:
                raise ValueError(f"Unknown FVPU opcode: '{self.op}'")

    def is_side_effect(self) -> bool:
        return self.op in SIDE_EFFECT_OPCODES

    def is_control_flow(self) -> bool:
        return self.op in CONTROL_FLOW_OPCODES

    def is_safe(self) -> bool:
        return self.op in SAFE_OPCODES

    def to_dict(self) -> dict:
        """Serialize to a plain dict (for MessagePack storage)."""
        return {
            "op": self.op.value,
            "args": self.args,
            "kwargs": self.kwargs,
            "label": self.label,
            "step_id": self.step_id,
            "timeout": self.timeout,
            "risk": self.risk,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "FBCInstruction":
        """Deserialize from a plain dict (from MessagePack)."""
        return cls(
            op=d["op"],
            args=d.get("args", []),
            kwargs=d.get("kwargs", {}),
            label=d.get("label"),
            step_id=d.get("step_id"),
            timeout=d.get("timeout", 30),
            risk=d.get("risk", "R0"),
        )


# ── Well-known EMIT event names ────────────────────────────────────────────────

class EmitEvent(str, Enum):
    """Standard event names for EMIT instructions."""
    SPEAKING    = "state.speaking"
    LISTENING   = "state.listening"
    THINKING    = "state.thinking"
    TOOL_START  = "tool.started"
    TOOL_DONE   = "tool.completed"
    PLAN_DONE   = "plan.compiled"
    JOB_DONE    = "job.completed"
    APPROVAL    = "approval.required"
    ERROR       = "error"
    CUSTOM      = "custom"
