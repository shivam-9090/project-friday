"""Local Software Fabric: typed capabilities and deterministic planning."""

from .models import (
    Capability, CapabilityPlan, CapabilityPlanStep, CapabilityRequest,
    CircuitBreakerPolicy, GPUResourceSnapshot, ProviderManifest,
    ResourceAdmission, ResourceBudget, ResourceRequirements, ResourceSnapshot,
    RetryPolicy, SoftwareExecutionEvidence,
)
from .executor import FabricAuthorizationError, SoftwareFabricExecutor
from .idempotency import (
    IdempotencyConflictError, IdempotencyInProgressError,
    InMemoryIdempotencyStore, PostgresIdempotencyStore,
)
from .planner import CapabilityPlanner, NoCapabilityPlan
from .registry import SoftwareRegistry
from .resilience import (
    CircuitOpenError, PermanentProviderError, ProviderCircuitBreaker,
    TransientProviderError,
)
from .resource_scheduler import (
    ResourceAdmissionError, ResourceLease, ResourceScheduler, SystemResourceProbe,
)

__all__ = [
    "Capability", "CapabilityPlan", "CapabilityPlanStep", "CapabilityPlanner",
    "CapabilityRequest", "CircuitBreakerPolicy", "CircuitOpenError",
    "FabricAuthorizationError", "IdempotencyConflictError",
    "IdempotencyInProgressError", "InMemoryIdempotencyStore", "NoCapabilityPlan",
    "PermanentProviderError", "PostgresIdempotencyStore",
    "ProviderCircuitBreaker",
    "GPUResourceSnapshot", "ProviderManifest", "ResourceAdmission",
    "ResourceAdmissionError", "ResourceBudget", "ResourceLease",
    "ResourceRequirements", "ResourceScheduler", "ResourceSnapshot", "RetryPolicy",
    "SoftwareExecutionEvidence", "SoftwareFabricExecutor", "SoftwareRegistry",
    "SystemResourceProbe", "TransientProviderError",
]
