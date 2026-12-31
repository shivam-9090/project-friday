from __future__ import annotations

from pathlib import Path

import pytest

from friday_core.software_fabric import (
    CapabilityPlan, CapabilityPlanner, CapabilityRequest, NoCapabilityPlan,
    ProviderManifest, SoftwareRegistry,
)


def _manifest(provider_id: str, capabilities, *, available: bool = True):
    return ProviderManifest(
        id=provider_id, name=provider_id, control_method="cli",
        available=available, capabilities=capabilities,
    )


def test_uniform_cost_prefers_reliable_verifiable_provider():
    registry = SoftwareRegistry([
        _manifest("slow", [{"id": "slow.inspect", "operation": "media.inspect", "latency_cost": 4}]),
        _manifest("ffprobe", [{
            "id": "ffprobe.inspect", "operation": "media.inspect", "latency_cost": 1,
            "reliability": 0.99, "independently_verifiable": True,
        }]),
    ])
    plan = CapabilityPlanner(registry).plan(CapabilityRequest(
        objective="inspect a video", required_operations=("media.inspect",)
    ))
    assert isinstance(plan, CapabilityPlan)
    assert [step.capability_id for step in plan.steps] == ["ffprobe.inspect"]


def test_dependencies_are_planned_before_requested_operation():
    registry = SoftwareRegistry([_manifest("ffmpeg", [
        {"id": "ffprobe.inspect", "operation": "media.inspect", "risk": "R0", "independently_verifiable": True},
        {"id": "ffmpeg.transcode", "operation": "media.transcode", "risk": "R1", "dependencies": ("media.inspect",)},
    ])])
    plan = CapabilityPlanner(registry).plan(CapabilityRequest(
        objective="transcode safely", required_operations=("media.transcode",),
        max_risk="R1", workspace="/approved/project",
    ))
    assert [step.operation for step in plan.steps] == ["media.inspect", "media.transcode"]
    assert plan.steps[1].depends_on == ("ffprobe.inspect",)


def test_constraints_are_enforced():
    registry = SoftwareRegistry([
        _manifest("offline", [{"id": "offline.render", "operation": "image.render"}], available=False),
        _manifest("comfy", [{
            "id": "comfy.render", "operation": "image.render", "risk": "R2",
            "modes": ("LOCAL",), "requires_workspace": True, "monetary_cost": 0.25,
        }]),
    ])
    planner = CapabilityPlanner(registry)
    invalid = [
        CapabilityRequest(objective="render", required_operations=("image.render",), max_risk="R1"),
        CapabilityRequest(objective="render", required_operations=("image.render",), max_risk="R2", mode="AWAY", workspace="/approved", monetary_budget=1),
        CapabilityRequest(objective="render", required_operations=("image.render",), max_risk="R2", workspace="/approved", monetary_budget=0.10),
    ]
    for request in invalid:
        with pytest.raises(NoCapabilityPlan):
            planner.plan(request)


def test_duplicate_ids_are_rejected():
    registry = SoftwareRegistry([_manifest("one", [{"id": "shared", "operation": "one"}])])
    with pytest.raises(ValueError, match="duplicate capability ID"):
        registry.register(_manifest("two", [{"id": "shared", "operation": "two"}]))


def test_bundled_ffmpeg_manifest_discovers_real_local_binaries():
    root = Path(__file__).resolve().parents[2]
    registry = SoftwareRegistry.from_directory(
        root / "friday_core" / "software_fabric" / "manifests"
    )

    provider = registry.provider("ffmpeg")
    assert provider is not None
    assert provider.available
    assert provider.executable == "/usr/bin/ffmpeg"
    assert {cap.operation for cap in provider.capabilities} == {
        "media.inspect", "media.transcode", "media.verify"
    }
    transcode = next(cap for cap in provider.capabilities if cap.operation == "media.transcode")
    assert transcode.resources.cpu_cores == 2
    assert transcode.resources.disk_mb == 1024
    inspect = next(cap for cap in provider.capabilities if cap.operation == "media.inspect")
    assert inspect.retry_policy.max_attempts == 2
    assert transcode.retry_policy.max_attempts == 1
    assert provider.circuit_breaker.failure_threshold == 3

    comfy = registry.provider("comfyui")
    assert comfy is not None
    image_generation = comfy.capabilities[0]
    assert image_generation.resources.gpu_count == 1
    assert image_generation.resources.vram_mb == 8192
    assert image_generation.retry_policy.max_attempts == 3
