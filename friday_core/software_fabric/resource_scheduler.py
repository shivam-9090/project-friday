"""Live resource admission and reservation for local software execution."""
from __future__ import annotations

import os
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import psutil  # type: ignore[import-untyped]

from .models import (
    GPUResourceSnapshot,
    ResourceAdmission,
    ResourceRequirements,
    ResourceSnapshot,
)


class ResourceProbe(Protocol):
    def snapshot(self, workspace: Path, *, include_gpu: bool) -> ResourceSnapshot: ...


class SystemResourceProbe:
    """Read host capacity without granting authority or mutating the machine."""

    _NVIDIA_QUERY = (
        "nvidia-smi",
        "--query-gpu=index,memory.total,memory.free",
        "--format=csv,noheader,nounits",
    )

    @staticmethod
    def _cpu_capacity() -> float:
        try:
            affinity = psutil.Process().cpu_affinity()
            if affinity:
                return float(len(affinity))
        except (AttributeError, NotImplementedError, psutil.Error):
            pass
        return float(psutil.cpu_count(logical=True) or os.cpu_count() or 1)

    @staticmethod
    def _existing_path(path: Path) -> Path:
        candidate = path.expanduser().resolve(strict=False)
        while not candidate.exists() and candidate != candidate.parent:
            candidate = candidate.parent
        return candidate

    def _gpus(self) -> tuple[tuple[GPUResourceSnapshot, ...], bool]:
        try:
            result = subprocess.run(
                self._NVIDIA_QUERY,
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
                shell=False,
            )
        except (OSError, subprocess.SubprocessError):
            return (), False
        if result.returncode != 0:
            return (), False

        gpus: list[GPUResourceSnapshot] = []
        try:
            for line in result.stdout.splitlines():
                if not line.strip():
                    continue
                index, total, available = (int(value.strip()) for value in line.split(","))
                gpus.append(GPUResourceSnapshot(
                    index=index,
                    total_vram_mb=total,
                    available_vram_mb=available,
                ))
        except (TypeError, ValueError):
            return (), False
        return tuple(sorted(gpus, key=lambda gpu: gpu.index)), True

    def snapshot(self, workspace: Path, *, include_gpu: bool) -> ResourceSnapshot:
        cpu_cores = self._cpu_capacity()
        cpu_utilization = min(100.0, max(0.0, psutil.cpu_percent(interval=0.05)))
        available_cpu = cpu_cores * (1.0 - cpu_utilization / 100.0)
        disk = psutil.disk_usage(self._existing_path(workspace))
        gpus, known = self._gpus() if include_gpu else ((), False)
        return ResourceSnapshot(
            cpu_total_cores=cpu_cores,
            cpu_available_cores=max(0.0, available_cpu),
            disk_available_mb=max(0, disk.free // (1024 * 1024)),
            gpus=gpus,
            gpu_inventory_known=known,
        )


class ResourceAdmissionError(RuntimeError):
    def __init__(self, admission: ResourceAdmission):
        super().__init__(admission.reason)
        self.admission = admission


@dataclass(frozen=True)
class _Reservation:
    requirements: ResourceRequirements
    gpu_indices: tuple[int, ...]


class ResourceLease:
    """Idempotently releases a scheduler reservation."""

    def __init__(self, scheduler: "ResourceScheduler", admission: ResourceAdmission):
        self._scheduler = scheduler
        self.admission = admission
        self._released = False

    def release(self) -> None:
        if not self._released:
            self._scheduler.release(self.admission.run_id)
            self._released = True

    def __enter__(self) -> "ResourceLease":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.release()


class ResourceScheduler:
    """Reserve peak resources atomically so concurrent jobs cannot overcommit."""

    def __init__(self, probe: ResourceProbe | None = None):
        self._probe = probe or SystemResourceProbe()
        self._lock = threading.RLock()
        self._reservations: dict[str, _Reservation] = {}

    @property
    def active_reservations(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._reservations))

    def _available_snapshot(self, snapshot: ResourceSnapshot) -> ResourceSnapshot:
        cpu_reserved = sum(item.requirements.cpu_cores for item in self._reservations.values())
        disk_reserved = sum(item.requirements.disk_mb for item in self._reservations.values())
        gpu_reserved: dict[int, int] = {}
        for item in self._reservations.values():
            for index in item.gpu_indices:
                gpu_reserved[index] = gpu_reserved.get(index, 0) + item.requirements.vram_mb

        gpus = tuple(gpu.model_copy(update={
            "available_vram_mb": max(
                0, gpu.available_vram_mb - gpu_reserved.get(gpu.index, 0)
            )
        }) for gpu in snapshot.gpus)
        return snapshot.model_copy(update={
            "cpu_available_cores": max(0.0, snapshot.cpu_available_cores - cpu_reserved),
            "disk_available_mb": max(0, snapshot.disk_available_mb - disk_reserved),
            "gpus": gpus,
        })

    @staticmethod
    def _decision(
        run_id: str,
        requirements: ResourceRequirements,
        snapshot: ResourceSnapshot,
    ) -> ResourceAdmission:
        if requirements.cpu_cores > snapshot.cpu_available_cores:
            return ResourceAdmission(
                run_id=run_id, allowed=False,
                reason=(f"insufficient CPU: requires {requirements.cpu_cores:g} cores, "
                        f"{snapshot.cpu_available_cores:g} available"),
                requirements=requirements, snapshot=snapshot,
            )
        if requirements.disk_mb > snapshot.disk_available_mb:
            return ResourceAdmission(
                run_id=run_id, allowed=False,
                reason=(f"insufficient disk: requires {requirements.disk_mb} MB, "
                        f"{snapshot.disk_available_mb} MB available"),
                requirements=requirements, snapshot=snapshot,
            )
        if requirements.gpu_count:
            if not snapshot.gpu_inventory_known:
                return ResourceAdmission(
                    run_id=run_id, allowed=False,
                    reason="GPU inventory is unavailable; refusing GPU-required execution",
                    requirements=requirements, snapshot=snapshot,
                )
            eligible = sorted(
                (gpu for gpu in snapshot.gpus
                 if gpu.available_vram_mb >= requirements.vram_mb),
                key=lambda gpu: (-gpu.available_vram_mb, gpu.index),
            )
            if len(eligible) < requirements.gpu_count:
                return ResourceAdmission(
                    run_id=run_id, allowed=False,
                    reason=(f"insufficient GPU/VRAM: requires {requirements.gpu_count} GPU(s) "
                            f"with {requirements.vram_mb} MB free each"),
                    requirements=requirements, snapshot=snapshot,
                )
            indices = tuple(gpu.index for gpu in eligible[:requirements.gpu_count])
        else:
            indices = ()
        return ResourceAdmission(
            run_id=run_id, allowed=True, reason="resources admitted",
            requirements=requirements, snapshot=snapshot, gpu_indices=indices,
        )

    def acquire(
        self,
        run_id: str,
        requirements: ResourceRequirements,
        workspace: str | Path,
    ) -> ResourceLease:
        if not run_id:
            raise ValueError("run_id is required for resource admission")
        with self._lock:
            if run_id in self._reservations:
                raise ValueError(f"run_id already has an active resource reservation: {run_id}")
            snapshot = self._probe.snapshot(
                Path(workspace), include_gpu=bool(requirements.gpu_count)
            )
            available = self._available_snapshot(snapshot)
            admission = self._decision(run_id, requirements, available)
            if not admission.allowed:
                raise ResourceAdmissionError(admission)
            self._reservations[run_id] = _Reservation(
                requirements=requirements,
                gpu_indices=admission.gpu_indices,
            )
            return ResourceLease(self, admission)

    def release(self, run_id: str) -> None:
        with self._lock:
            self._reservations.pop(run_id, None)
