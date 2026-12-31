from __future__ import annotations

import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from friday_core.software_fabric import (
    CapabilityPlanner,
    CapabilityRequest,
    GPUResourceSnapshot,
    NoCapabilityPlan,
    ProviderManifest,
    ResourceAdmissionError,
    ResourceBudget,
    ResourceRequirements,
    ResourceScheduler,
    ResourceSnapshot,
    SoftwareExecutionEvidence,
    SoftwareFabricExecutor,
    SoftwareRegistry,
    SystemResourceProbe,
)


class StaticProbe:
    def __init__(self, snapshot: ResourceSnapshot):
        self.value = snapshot
        self.include_gpu_calls: list[bool] = []

    def snapshot(self, workspace: Path, *, include_gpu: bool) -> ResourceSnapshot:
        self.include_gpu_calls.append(include_gpu)
        return self.value


def _snapshot(
    *,
    cpu: float = 4,
    disk: int = 10_000,
    gpus: tuple[GPUResourceSnapshot, ...] = (),
    gpu_known: bool = True,
) -> ResourceSnapshot:
    return ResourceSnapshot(
        cpu_total_cores=cpu,
        cpu_available_cores=cpu,
        disk_available_mb=disk,
        gpus=gpus,
        gpu_inventory_known=gpu_known,
    )


def _manifest(provider_id: str, capability: dict) -> ProviderManifest:
    return ProviderManifest(
        id=provider_id,
        name=provider_id,
        control_method="cli",
        capabilities=(capability,),
    )


def _evidence(run_id: str = "resource-run") -> SoftwareExecutionEvidence:
    now = datetime.utcnow()
    return SoftwareExecutionEvidence(
        run_id=run_id,
        provider_id="worker",
        capability_id="worker.render",
        operation="image.render",
        workspace="/tmp",
        command=("worker",),
        started_at=now,
        completed_at=now,
        return_code=0,
        verified=True,
    )


def test_vram_requirement_requires_a_gpu():
    with pytest.raises(ValidationError, match="vram_mb requires gpu_count"):
        ResourceRequirements(vram_mb=1024)


def test_planner_filters_providers_by_resource_budget():
    registry = SoftwareRegistry([
        _manifest("gpu", {
            "id": "gpu.render",
            "operation": "image.render",
            "compute_cost": 0.1,
            "resources": {"cpu_cores": 1, "gpu_count": 1, "vram_mb": 8192},
        }),
        _manifest("cpu", {
            "id": "cpu.render",
            "operation": "image.render",
            "compute_cost": 3,
            "resources": {"cpu_cores": 4, "disk_mb": 512},
        }),
    ])

    plan = CapabilityPlanner(registry).plan(CapabilityRequest(
        objective="render without a GPU",
        required_operations=("image.render",),
        resource_budget=ResourceBudget(cpu_cores=8, gpu_count=0, disk_mb=1024),
    ))

    assert [step.capability_id for step in plan.steps] == ["cpu.render"]
    assert plan.peak_resources == ResourceRequirements(cpu_cores=4, disk_mb=512)

    with pytest.raises(NoCapabilityPlan):
        CapabilityPlanner(registry).plan(CapabilityRequest(
            objective="render on a tiny machine",
            required_operations=("image.render",),
            resource_budget=ResourceBudget(cpu_cores=1, gpu_count=0, disk_mb=128),
        ))


def test_scheduler_reserves_cpu_disk_and_gpu_until_release(tmp_path):
    probe = StaticProbe(_snapshot(
        cpu=4,
        disk=1000,
        gpus=(GPUResourceSnapshot(
            index=0, total_vram_mb=12_000, available_vram_mb=10_000,
        ),),
    ))
    scheduler = ResourceScheduler(probe)
    first = scheduler.acquire(
        "first",
        ResourceRequirements(cpu_cores=3, gpu_count=1, vram_mb=8000, disk_mb=800),
        tmp_path,
    )

    assert scheduler.active_reservations == ("first",)
    assert first.admission.gpu_indices == (0,)
    with pytest.raises(ResourceAdmissionError, match="insufficient CPU") as denied:
        scheduler.acquire(
            "second",
            ResourceRequirements(cpu_cores=2, gpu_count=1, vram_mb=3000, disk_mb=100),
            tmp_path,
        )
    assert not denied.value.admission.allowed

    first.release()
    with scheduler.acquire(
        "second",
        ResourceRequirements(cpu_cores=2, gpu_count=1, vram_mb=3000, disk_mb=100),
        tmp_path,
    ):
        assert scheduler.active_reservations == ("second",)
    assert scheduler.active_reservations == ()
    assert probe.include_gpu_calls == [True, True, True]


def test_scheduler_fails_closed_when_gpu_inventory_is_unknown(tmp_path):
    scheduler = ResourceScheduler(StaticProbe(_snapshot(gpu_known=False)))

    with pytest.raises(ResourceAdmissionError, match="GPU inventory is unavailable"):
        scheduler.acquire(
            "gpu-run",
            ResourceRequirements(gpu_count=1, vram_mb=4096),
            tmp_path,
        )


def test_concurrent_admission_allows_only_one_oversubscribing_job(tmp_path):
    scheduler = ResourceScheduler(StaticProbe(_snapshot(cpu=4, disk=1000)))
    start = threading.Barrier(3)
    release = threading.Event()
    outcomes: queue.Queue[str] = queue.Queue()

    def contend(run_id: str) -> None:
        start.wait()
        try:
            lease = scheduler.acquire(
                run_id,
                ResourceRequirements(cpu_cores=3, disk_mb=600),
                tmp_path,
            )
        except ResourceAdmissionError:
            outcomes.put("denied")
            return
        outcomes.put("admitted")
        release.wait(timeout=2)
        lease.release()

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(contend, run_id) for run_id in ("one", "two")]
        start.wait()
        observed = sorted(outcomes.get(timeout=2) for _ in range(2))
        release.set()
        for future in futures:
            future.result(timeout=2)

    assert observed == ["admitted", "denied"]
    assert scheduler.active_reservations == ()


def test_executor_admits_resources_records_evidence_and_releases(tmp_path):
    registry = SoftwareRegistry([_manifest("worker", {
        "id": "worker.render",
        "operation": "image.render",
        "resources": {"cpu_cores": 2, "disk_mb": 100},
    })])
    scheduler = ResourceScheduler(StaticProbe(_snapshot(cpu=4, disk=1000)))
    adapter = SimpleNamespace(execute=lambda *args, **kwargs: _evidence(kwargs["run_id"]))
    executor = SoftwareFabricExecutor(
        registry,
        {"worker": adapter},
        resource_scheduler=scheduler,
    )

    evidence = executor.execute(
        "worker.render", {}, workspace=tmp_path, run_id="admitted-run",
    )

    assert evidence.resource_admission is not None
    assert evidence.resource_admission.allowed
    assert evidence.resource_admission.requirements.cpu_cores == 2
    assert scheduler.active_reservations == ()


def test_executor_denies_before_adapter_and_releases_after_failure(tmp_path):
    registry = SoftwareRegistry([_manifest("worker", {
        "id": "worker.render",
        "operation": "image.render",
        "resources": {"cpu_cores": 2, "disk_mb": 100},
    })])
    scheduler = ResourceScheduler(StaticProbe(_snapshot(cpu=1, disk=1000)))
    calls = []
    adapter = SimpleNamespace(execute=lambda *args, **kwargs: calls.append("called"))
    executor = SoftwareFabricExecutor(
        registry,
        {"worker": adapter},
        resource_scheduler=scheduler,
    )

    with pytest.raises(ResourceAdmissionError, match="insufficient CPU"):
        executor.execute("worker.render", {}, workspace=tmp_path, run_id="denied")
    assert calls == []
    assert scheduler.active_reservations == ()

    scheduler = ResourceScheduler(StaticProbe(_snapshot(cpu=4, disk=1000)))
    adapter.execute = lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("boom"))
    executor.resource_scheduler = scheduler
    with pytest.raises(RuntimeError, match="boom"):
        executor.execute("worker.render", {}, workspace=tmp_path, run_id="failed")
    assert scheduler.active_reservations == ()


def test_system_probe_reports_real_cpu_and_disk_without_gpu_probe(tmp_path):
    snapshot = SystemResourceProbe().snapshot(tmp_path, include_gpu=False)

    assert snapshot.cpu_total_cores >= 1
    assert 0 <= snapshot.cpu_available_cores <= snapshot.cpu_total_cores
    assert snapshot.disk_available_mb > 0
    assert not snapshot.gpu_inventory_known
