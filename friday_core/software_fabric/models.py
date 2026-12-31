"""Typed contracts for locally installed software providers."""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from friday_core.kernel.models import RiskLevel

ControlMethod = Literal["local_api", "plugin", "cli", "mcp", "dbus", "accessibility", "vision"]
OperatingModeName = Literal["LOCAL", "AWAY", "LOCKED", "EMERGENCY"]
FailureClassification = Literal["none", "transient", "permanent"]


class RetryPolicy(BaseModel):
    """Bounded retry policy for one capability."""

    model_config = ConfigDict(frozen=True)

    max_attempts: int = Field(default=1, ge=1, le=5)
    initial_backoff_seconds: float = Field(default=0.25, ge=0.0, le=30.0)
    backoff_multiplier: float = Field(default=2.0, ge=1.0, le=10.0)
    max_backoff_seconds: float = Field(default=5.0, ge=0.0, le=60.0)


class CircuitBreakerPolicy(BaseModel):
    """Provider-level failure threshold and recovery probe delay."""

    model_config = ConfigDict(frozen=True)

    failure_threshold: int = Field(default=3, ge=1, le=100)
    recovery_timeout_seconds: float = Field(default=30.0, ge=0.0, le=3600.0)


class ResourceRequirements(BaseModel):
    """Peak resources one capability execution must reserve."""

    model_config = ConfigDict(frozen=True)

    cpu_cores: float = Field(default=0.0, ge=0.0)
    gpu_count: int = Field(default=0, ge=0)
    vram_mb: int = Field(default=0, ge=0)
    disk_mb: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _vram_requires_gpu(self) -> "ResourceRequirements":
        if self.vram_mb and not self.gpu_count:
            raise ValueError("vram_mb requires gpu_count to be greater than zero")
        return self

    @classmethod
    def peak(cls, requirements: tuple["ResourceRequirements", ...]) -> "ResourceRequirements":
        if not requirements:
            return cls()
        return cls(
            cpu_cores=max(item.cpu_cores for item in requirements),
            gpu_count=max(item.gpu_count for item in requirements),
            vram_mb=max(item.vram_mb for item in requirements),
            disk_mb=max(item.disk_mb for item in requirements),
        )


class ResourceBudget(BaseModel):
    """Optional planning ceiling; ``None`` means the dimension is unrestricted."""

    model_config = ConfigDict(frozen=True)

    cpu_cores: float | None = Field(default=None, ge=0.0)
    gpu_count: int | None = Field(default=None, ge=0)
    vram_mb: int | None = Field(default=None, ge=0)
    disk_mb: int | None = Field(default=None, ge=0)

    def allows(self, requirements: ResourceRequirements) -> bool:
        return all((
            self.cpu_cores is None or requirements.cpu_cores <= self.cpu_cores,
            self.gpu_count is None or requirements.gpu_count <= self.gpu_count,
            self.vram_mb is None or requirements.vram_mb <= self.vram_mb,
            self.disk_mb is None or requirements.disk_mb <= self.disk_mb,
        ))


class GPUResourceSnapshot(BaseModel):
    model_config = ConfigDict(frozen=True)

    index: int = Field(ge=0)
    total_vram_mb: int = Field(ge=0)
    available_vram_mb: int = Field(ge=0)


class ResourceSnapshot(BaseModel):
    """Capacity visible to the scheduler before a new reservation is made."""

    model_config = ConfigDict(frozen=True)

    cpu_total_cores: float = Field(ge=0.0)
    cpu_available_cores: float = Field(ge=0.0)
    disk_available_mb: int = Field(ge=0)
    gpus: tuple[GPUResourceSnapshot, ...] = ()
    gpu_inventory_known: bool = False


class ResourceAdmission(BaseModel):
    """Auditable decision produced at the execution admission boundary."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    allowed: bool
    reason: str
    requirements: ResourceRequirements
    snapshot: ResourceSnapshot
    gpu_indices: tuple[int, ...] = ()


class Capability(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    operation: str
    description: str = ""
    entrypoint: str | None = None
    risk: RiskLevel = "R0"
    modes: frozenset[OperatingModeName] = frozenset({"LOCAL"})
    dependencies: tuple[str, ...] = ()
    requires_workspace: bool = False
    latency_cost: float = Field(default=0.0, ge=0.0)
    compute_cost: float = Field(default=0.0, ge=0.0)
    monetary_cost: float = Field(default=0.0, ge=0.0)
    reliability: float = Field(default=0.5, ge=0.0, le=1.0)
    independently_verifiable: bool = False
    resources: ResourceRequirements = Field(default_factory=ResourceRequirements)
    retry_policy: RetryPolicy = Field(default_factory=RetryPolicy)


class ProviderManifest(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    version: str = "1"
    control_method: ControlMethod
    available: bool = True
    executable: str | None = None
    endpoint: str | None = None
    capabilities: tuple[Capability, ...]
    circuit_breaker: CircuitBreakerPolicy = Field(default_factory=CircuitBreakerPolicy)

    @model_validator(mode="after")
    def _unique_capability_ids(self) -> "ProviderManifest":
        ids = [capability.id for capability in self.capabilities]
        if len(ids) != len(set(ids)):
            raise ValueError(f"provider {self.id!r} contains duplicate capability IDs")
        return self


class CapabilityRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    objective: str
    required_operations: tuple[str, ...]
    mode: OperatingModeName = "LOCAL"
    max_risk: RiskLevel = "R1"
    workspace: str | None = None
    monetary_budget: float = Field(default=0.0, ge=0.0)
    resource_budget: ResourceBudget = Field(default_factory=ResourceBudget)

    @model_validator(mode="after")
    def _has_operations(self) -> "CapabilityRequest":
        if not self.required_operations:
            raise ValueError("at least one required operation is needed")
        return self


class CapabilityPlanStep(BaseModel):
    model_config = ConfigDict(frozen=True)

    provider_id: str
    capability_id: str
    operation: str
    depends_on: tuple[str, ...] = ()
    estimated_cost: float
    resources: ResourceRequirements = Field(default_factory=ResourceRequirements)


class CapabilityPlan(BaseModel):
    model_config = ConfigDict(frozen=True)

    objective: str
    steps: tuple[CapabilityPlanStep, ...]
    total_cost: float
    monetary_cost: float
    peak_resources: ResourceRequirements = Field(default_factory=ResourceRequirements)


class SoftwareExecutionEvidence(BaseModel):
    """Auditable result of one authorized provider operation."""

    model_config = ConfigDict(frozen=True)

    run_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    provider_id: str
    capability_id: str
    operation: str
    workspace: str
    command: tuple[str, ...]
    started_at: datetime
    completed_at: datetime
    return_code: int | None = None
    timed_out: bool = False
    stdout: str = ""
    stderr: str = ""
    verified: bool = False
    verification: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    resource_admission: ResourceAdmission | None = None
    attempt_count: int = Field(default=1, ge=1)
    failure_classification: FailureClassification = "none"
    idempotency_key: str | None = None
    idempotency_replayed: bool = False

    @property
    def success(self) -> bool:
        return self.return_code == 0 and self.verified and not self.timed_out and not self.error
