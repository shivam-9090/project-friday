"""Constrained uniform-cost planning across installed software capabilities."""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field

from .models import (
    Capability,
    CapabilityPlan,
    CapabilityPlanStep,
    CapabilityRequest,
    ResourceRequirements,
)
from .registry import SoftwareRegistry

_RISK_RANK = {"R0": 0, "R1": 1, "R2": 2, "R3": 3}
_RISK_COST = {"R0": 0.0, "R1": 2.0, "R2": 8.0, "R3": 25.0}


def capability_peak(requirements: tuple[ResourceRequirements, ...]) -> ResourceRequirements:
    return ResourceRequirements.peak(requirements)


class NoCapabilityPlan(RuntimeError):
    pass


@dataclass(order=True)
class _SearchNode:
    cost: float
    serial: int
    unresolved: tuple[str, ...] = field(compare=False)
    chosen: tuple[tuple[str, Capability], ...] = field(compare=False)
    money: float = field(compare=False)


class CapabilityPlanner:
    """Select the lowest-cost valid capability graph with explainable weights."""

    def __init__(self, registry: SoftwareRegistry):
        self.registry = registry

    @staticmethod
    def capability_cost(capability: Capability) -> float:
        verification_bonus = 1.0 if capability.independently_verifiable else 0.0
        reliability_bonus = 2.0 * capability.reliability
        raw = (
            _RISK_COST[capability.risk] + capability.latency_cost
            + capability.compute_cost + capability.monetary_cost
            - verification_bonus - reliability_bonus
        )
        return max(0.001, raw)

    def _allowed(self, capability: Capability, request: CapabilityRequest) -> bool:
        return (
            _RISK_RANK[capability.risk] <= _RISK_RANK[request.max_risk]
            and request.mode in capability.modes
            and (not capability.requires_workspace or bool(request.workspace))
            and request.resource_budget.allows(capability.resources)
        )

    def plan(self, request: CapabilityRequest) -> CapabilityPlan:
        initial = tuple(sorted(set(request.required_operations)))
        queue = [_SearchNode(0.0, 0, initial, (), 0.0)]
        best: dict[tuple[tuple[str, ...], tuple[str, ...]], float] = {}
        serial = 0
        while queue:
            node = heapq.heappop(queue)
            if not node.unresolved:
                return self._build_plan(request, node)
            chosen_ids = tuple(sorted(cap.id for _provider, cap in node.chosen))
            state = (node.unresolved, chosen_ids)
            if node.cost > best.get(state, float("inf")):
                continue
            best[state] = node.cost
            operation = node.unresolved[0]
            fulfilled = {cap.operation for _provider, cap in node.chosen}
            for provider, capability in self.registry.capabilities_for(operation):
                if not self._allowed(capability, request):
                    continue
                if any(cap.id == capability.id for _provider, cap in node.chosen):
                    continue
                money = node.money + capability.monetary_cost
                if money > request.monetary_budget:
                    continue
                remaining = set(node.unresolved[1:])
                remaining.update(dep for dep in capability.dependencies if dep not in fulfilled)
                serial += 1
                heapq.heappush(queue, _SearchNode(
                    node.cost + self.capability_cost(capability), serial,
                    tuple(sorted(remaining)), node.chosen + ((provider.id, capability),), money,
                ))
        raise NoCapabilityPlan(f"no valid capability plan for operations: {', '.join(initial)}")

    def _build_plan(self, request: CapabilityRequest, node: _SearchNode) -> CapabilityPlan:
        by_operation = {cap.operation: cap for _provider, cap in node.chosen}
        provider_by_id = {cap.id: provider for provider, cap in node.chosen}
        emitted: set[str] = set()
        steps: list[CapabilityPlanStep] = []

        def emit(capability: Capability) -> None:
            if capability.id in emitted:
                return
            for dependency in capability.dependencies:
                emit(by_operation[dependency])
            steps.append(CapabilityPlanStep(
                provider_id=provider_by_id[capability.id], capability_id=capability.id,
                operation=capability.operation,
                depends_on=tuple(by_operation[dep].id for dep in capability.dependencies),
                estimated_cost=self.capability_cost(capability),
                resources=capability.resources,
            ))
            emitted.add(capability.id)

        for _provider, capability in node.chosen:
            emit(capability)
        return CapabilityPlan(
            objective=request.objective, steps=tuple(steps),
            total_cost=node.cost, monetary_cost=node.money,
            peak_resources=capability_peak(tuple(step.resources for step in steps)),
        )
