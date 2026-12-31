"""friday_core/kernel/models.py

Intent Intermediate Representation (IR) for the Friday Cognitive Runtime.

The LLM produces tool calls. The compiler validates them and produces an
ExecutionPlan — a typed, dependency-ordered list of ExecutionSteps that the
Executor can safely run.

These models are the contract between the Brain and the Execution Kernel.
Nothing is executed until a valid ExecutionPlan exists.
"""
from __future__ import annotations

import hashlib
import json
import uuid
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


# ── Risk Levels ────────────────────────────────────────────────────────────────
# Aligned with ToolRegistry.get_risk_level() in backend/friday/tools.py
# R0  safe read-only          → always allowed
# R1  mild side-effect        → logged, optional confirmation
# R2  significant side-effect → verbal or DB confirmation required
# R3  destructive / full sys  → blocked unless explicitly approved
RiskLevel = Literal["R0", "R1", "R2", "R3"]

# Source channels — matches orchestrator and LiveKit agent sources
SourceChannel = Literal["pc", "phone", "phone_voice", "livekit"]

# Where execution happens
DeviceTarget = Literal["pc", "phone", "any"]

# Output modality
ResponseMode = Literal["text", "voice", "both"]

# Execution run state
RunState = Literal["pending", "running", "completed", "failed", "cancelled"]


# ── Compile evidence ──────────────────────────────────────────────────────────

class CapabilitySnapshot(BaseModel):
    """Immutable capability contract used to compile one or more steps.

    The schema is stored as canonical JSON rather than a mutable dictionary so
    an in-memory registry refresh cannot silently rewrite historical evidence.
    """

    model_config = ConfigDict(frozen=True)

    step_id: str
    tool: str
    argument_schema_json: str
    argument_schema_hash: str
    risk: RiskLevel
    device: DeviceTarget
    timeout_seconds: int = Field(ge=1)
    run_in_background: bool = False
    retry_safe: bool = False

    @classmethod
    def from_schema(
        cls,
        *,
        step_id: str,
        tool: str,
        argument_schema: dict[str, Any],
        risk: RiskLevel,
        device: DeviceTarget,
        timeout_seconds: int,
        run_in_background: bool,
        retry_safe: bool = False,
    ) -> "CapabilitySnapshot":
        schema_json = json.dumps(
            argument_schema,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return cls(
            step_id=step_id,
            tool=tool,
            argument_schema_json=schema_json,
            argument_schema_hash=hashlib.sha256(schema_json.encode()).hexdigest(),
            risk=risk,
            device=device,
            timeout_seconds=timeout_seconds,
            run_in_background=run_in_background,
            retry_safe=retry_safe,
        )

    @property
    def argument_schema(self) -> dict[str, Any]:
        """Return a fresh decoded copy of the captured JSON Schema."""
        return json.loads(self.argument_schema_json)


class PolicySnapshot(BaseModel):
    """Policy configuration and execution modes active at compile time."""

    model_config = ConfigDict(frozen=True)

    version: str
    kernel_mode: str
    operating_mode: str
    confirm_r2: bool | None = None
    auto_approve_r3: bool | None = None


class CompilationSnapshot(BaseModel):
    """Self-contained evidence needed to audit or assess replay safety."""

    model_config = ConfigDict(frozen=True)

    tool_schema_hash: str
    policy: PolicySnapshot
    capabilities: tuple[CapabilitySnapshot, ...] = ()

    def is_compatible_with(self, *, tool_schema_hash: str, policy_version: str) -> bool:
        """Return whether replay uses the same registry and policy contracts."""
        return (
            self.tool_schema_hash == tool_schema_hash
            and self.policy.version == policy_version
        )


# ── Retry policy ─────────────────────────────────────────────────────────────

class ExecutionRetryPolicy(BaseModel):
    """Bounded retry contract compiled into a tool execution step."""

    model_config = ConfigDict(frozen=True)

    max_attempts: int = Field(default=1, ge=1, le=3)
    initial_backoff_seconds: float = Field(default=0.1, ge=0.0, le=5.0)
    backoff_multiplier: float = Field(default=2.0, ge=1.0, le=4.0)
    max_backoff_seconds: float = Field(default=1.0, ge=0.0, le=10.0)


# ── Step ───────────────────────────────────────────────────────────────────────

class ExecutionStep(BaseModel):
    """One validated tool call within an execution plan.

    The compiler assigns all fields. Callers must not set risk or device
    directly — the Policy engine fills those in.
    """
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    depends_on: list[str] = Field(default_factory=list)
    risk: RiskLevel = "R0"
    timeout_seconds: int = 30
    idempotency_key: str | None = None
    retry_policy: ExecutionRetryPolicy = Field(default_factory=ExecutionRetryPolicy)
    retry_safe: bool = False
    device: DeviceTarget = "any"
    # Background jobs should route to arq, not inline execution
    run_in_background: bool = False

    # Runtime-filled result fields (not set by compiler)
    result: str | None = None
    error: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    retries: int = 0


# ── Plan ───────────────────────────────────────────────────────────────────────

class ExecutionPlan(BaseModel):
    """A fully validated, ordered list of ExecutionSteps for one conversation turn.

    Produced by the Compiler. Consumed by the Executor.
    The kernel never mutates a plan after compilation — steps are immutable.
    """
    request_id: uuid.UUID = Field(default_factory=uuid.uuid4)
    conversation_id: uuid.UUID | None = None
    source: SourceChannel = "pc"
    response_mode: ResponseMode = "text"
    steps: list[ExecutionStep] = Field(default_factory=list)
    compiled_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC).replace(tzinfo=None)
    )
    user_text: str = ""
    compile_snapshot: CompilationSnapshot | None = None

    @model_validator(mode="after")
    def _no_duplicate_ids(self) -> "ExecutionPlan":
        ids = [s.id for s in self.steps]
        if len(ids) != len(set(ids)):
            raise ValueError("ExecutionPlan contains duplicate step IDs")
        return self

    @model_validator(mode="after")
    def _valid_depends_on(self) -> "ExecutionPlan":
        ids = {s.id for s in self.steps}
        for step in self.steps:
            for dep in step.depends_on:
                if dep not in ids:
                    raise ValueError(
                        f"Step '{step.id}' depends_on unknown step '{dep}'"
                    )
        return self

    @property
    def step_map(self) -> dict[str, ExecutionStep]:
        return {s.id: s for s in self.steps}

    def topo_sorted(self) -> list[ExecutionStep]:
        """Returns steps in dependency-safe topological order (Kahn's algorithm)."""
        from collections import deque
        in_degree: dict[str, int] = {s.id: 0 for s in self.steps}
        adjacency: dict[str, list[str]] = {s.id: [] for s in self.steps}
        for step in self.steps:
            for dep in step.depends_on:
                adjacency[dep].append(step.id)
                in_degree[step.id] += 1

        queue: deque[str] = deque(
            sid for sid, deg in in_degree.items() if deg == 0
        )
        result: list[ExecutionStep] = []
        sm = self.step_map
        while queue:
            sid = queue.popleft()
            result.append(sm[sid])
            for neighbor in adjacency[sid]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        if len(result) != len(self.steps):
            raise ValueError("ExecutionPlan contains a dependency cycle")
        return result


# ── Turn Context ───────────────────────────────────────────────────────────────

class TurnContext(BaseModel):
    """Lightweight context passed from the Brain to the Kernel per tool call."""
    conversation_id: uuid.UUID | None = None
    source: SourceChannel = "pc"
    user_text: str = ""
    response_mode: ResponseMode = "text"
    generation_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
