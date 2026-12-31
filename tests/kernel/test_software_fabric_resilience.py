from __future__ import annotations

import datetime
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from friday_core.software_fabric import (
    CircuitOpenError,
    GPUResourceSnapshot,
    IdempotencyConflictError,
    IdempotencyInProgressError,
    InMemoryIdempotencyStore,
    PostgresIdempotencyStore,
    ProviderCircuitBreaker,
    ProviderManifest,
    ResourceScheduler,
    ResourceSnapshot,
    SoftwareExecutionEvidence,
    SoftwareFabricExecutor,
    SoftwareRegistry,
)


class StaticProbe:
    def snapshot(self, workspace: Path, *, include_gpu: bool) -> ResourceSnapshot:
        return ResourceSnapshot(
            cpu_total_cores=8,
            cpu_available_cores=8,
            disk_available_mb=10_000,
            gpus=(GPUResourceSnapshot(
                index=0, total_vram_mb=24_000, available_vram_mb=24_000,
            ),) if include_gpu else (),
            gpu_inventory_known=include_gpu,
        )


def _registry(
    *,
    max_attempts: int = 1,
    threshold: int = 3,
    recovery: float = 30,
) -> SoftwareRegistry:
    return SoftwareRegistry([ProviderManifest(
        id="worker",
        name="worker",
        control_method="cli",
        capabilities=({
            "id": "worker.render",
            "operation": "image.render",
            "retry_policy": {
                "max_attempts": max_attempts,
                "initial_backoff_seconds": 0.1,
                "backoff_multiplier": 2,
                "max_backoff_seconds": 1,
            },
        },),
        circuit_breaker={
            "failure_threshold": threshold,
            "recovery_timeout_seconds": recovery,
        },
    )])


def _evidence(
    run_id: str,
    *,
    success: bool = True,
    timed_out: bool = False,
) -> SoftwareExecutionEvidence:
    now = datetime.datetime.utcnow()
    return SoftwareExecutionEvidence(
        run_id=run_id,
        provider_id="worker",
        capability_id="worker.render",
        operation="image.render",
        workspace="/tmp",
        command=("worker",),
        started_at=now,
        completed_at=now,
        return_code=0 if success else -9,
        timed_out=timed_out,
        verified=success,
        error=None if success else "provider timed out",
    )


def _executor(registry, adapter, **kwargs) -> SoftwareFabricExecutor:
    return SoftwareFabricExecutor(
        registry,
        {"worker": adapter},
        resource_scheduler=ResourceScheduler(StaticProbe()),
        **kwargs,
    )


def test_transient_exception_retries_with_bounded_backoff(tmp_path):
    calls = []
    delays = []

    def execute(*args, **kwargs):
        calls.append(kwargs["run_id"])
        if len(calls) < 3:
            raise TimeoutError("temporary timeout")
        return _evidence(kwargs["run_id"])

    executor = _executor(
        _registry(max_attempts=3),
        SimpleNamespace(execute=execute),
        sleep_fn=delays.append,
    )
    evidence = executor.execute(
        "worker.render", {}, workspace=tmp_path, run_id="retry-run",
    )

    assert calls == ["retry-run", "retry-run", "retry-run"]
    assert delays == [0.1, 0.2]
    assert evidence.success
    assert evidence.attempt_count == 3
    assert evidence.failure_classification == "none"
    assert executor.resource_scheduler.active_reservations == ()


def test_timed_out_evidence_is_retried_but_permanent_error_is_not(tmp_path):
    results = [
        _evidence("evidence-run", success=False, timed_out=True),
        _evidence("evidence-run"),
    ]
    executor = _executor(
        _registry(max_attempts=2),
        SimpleNamespace(execute=lambda *args, **kwargs: results.pop(0)),
        sleep_fn=lambda _delay: None,
    )
    evidence = executor.execute(
        "worker.render", {}, workspace=tmp_path, run_id="evidence-run",
    )
    assert evidence.success
    assert evidence.attempt_count == 2

    calls = []

    def permanent(*args, **kwargs):
        calls.append("called")
        raise ValueError("bad workflow")

    executor = _executor(
        _registry(max_attempts=3),
        SimpleNamespace(execute=permanent),
        sleep_fn=lambda delay: pytest.fail(f"must not sleep for permanent failure: {delay}"),
    )
    with pytest.raises(ValueError, match="bad workflow"):
        executor.execute("worker.render", {}, workspace=tmp_path)
    assert calls == ["called"]


def test_provider_circuit_opens_and_recovers_with_one_half_open_probe(tmp_path):
    now = [100.0]
    breaker = ProviderCircuitBreaker(clock=lambda: now[0])
    calls = []

    def failing(*args, **kwargs):
        calls.append("failure")
        raise TimeoutError("offline")

    executor = _executor(
        _registry(threshold=2, recovery=10),
        SimpleNamespace(execute=failing),
        circuit_breaker=breaker,
    )
    for _ in range(2):
        with pytest.raises(TimeoutError):
            executor.execute("worker.render", {}, workspace=tmp_path)
    with pytest.raises(CircuitOpenError, match="provider circuit is open"):
        executor.execute("worker.render", {}, workspace=tmp_path)
    assert calls == ["failure", "failure"]

    now[0] += 10
    policy = _registry(threshold=2, recovery=10).provider("worker").circuit_breaker
    breaker.before_call("worker", policy)
    with pytest.raises(CircuitOpenError):
        breaker.before_call("worker", policy)
    breaker.record_success("worker")
    assert breaker.state("worker") == (0, False, False)


def test_idempotency_replays_success_and_rejects_changed_request(tmp_path):
    store = InMemoryIdempotencyStore()
    calls = []

    def execute(*args, **kwargs):
        calls.append(kwargs["run_id"])
        return _evidence(kwargs["run_id"])

    executor = _executor(
        _registry(),
        SimpleNamespace(execute=execute),
        idempotency_store=store,
    )
    first = executor.execute(
        "worker.render", {"prompt": "one"}, workspace=tmp_path,
        run_id="original", idempotency_key="render-one",
    )
    replay = executor.execute(
        "worker.render", {"prompt": "one"}, workspace=tmp_path,
        run_id="replay", idempotency_key="render-one",
    )

    assert first.success
    assert replay.success
    assert replay.idempotency_replayed
    assert replay.run_id == "original"
    assert calls == ["original"]

    with pytest.raises(IdempotencyConflictError, match="different request"):
        executor.execute(
            "worker.render", {"prompt": "changed"}, workspace=tmp_path,
            idempotency_key="render-one",
        )


def test_idempotency_rejects_live_claim_and_reclaims_failed_claim():
    store = InMemoryIdempotencyStore()
    claim = dict(
        key="shared",
        fingerprint="abc",
        provider_id="worker",
        capability_id="worker.render",
        lease_seconds=30,
    )
    assert store.claim(**claim, run_id="one").status == "claimed"
    with pytest.raises(IdempotencyInProgressError):
        store.claim(**claim, run_id="two")
    store.fail("shared", "one", "failed")
    assert store.claim(**claim, run_id="two").status == "claimed"


def test_idempotency_requires_store_and_canonical_json_arguments(tmp_path):
    executor = _executor(
        _registry(),
        SimpleNamespace(execute=lambda *args, **kwargs: _evidence(kwargs["run_id"])),
    )
    with pytest.raises(RuntimeError, match="idempotency store is unavailable"):
        executor.execute(
            "worker.render", {}, workspace=tmp_path, idempotency_key="missing-store",
        )

    executor.idempotency_store = InMemoryIdempotencyStore()
    with pytest.raises(ValueError, match="JSON-serializable"):
        executor.execute(
            "worker.render", {"invalid": object()}, workspace=tmp_path,
            idempotency_key="invalid-json",
        )


def test_postgres_idempotency_store_persists_verified_replay():
    from friday_core.database import (
        SoftwareIdempotencyRecord,
        async_session_maker,
        init_db,
        run_db_sync,
    )
    from sqlalchemy import delete

    key = f"test-{uuid.uuid4()}"
    store = PostgresIdempotencyStore()

    async def setup():
        await init_db()
        async with async_session_maker() as session:
            await session.execute(delete(SoftwareIdempotencyRecord).where(
                SoftwareIdempotencyRecord.idempotency_key == key
            ))
            await session.commit()

    run_db_sync(setup())
    try:
        claim = store.claim(
            key=key,
            fingerprint="fingerprint",
            provider_id="worker",
            capability_id="worker.render",
            run_id="owner",
            lease_seconds=30,
        )
        assert claim.status == "claimed"
        evidence = _evidence("owner").model_dump(mode="json")
        store.complete(key, "owner", evidence)
        replay = store.claim(
            key=key,
            fingerprint="fingerprint",
            provider_id="worker",
            capability_id="worker.render",
            run_id="other",
            lease_seconds=30,
        )
        assert replay.status == "replay"
        assert replay.evidence["run_id"] == "owner"
    finally:
        async def cleanup():
            async with async_session_maker() as session:
                await session.execute(delete(SoftwareIdempotencyRecord).where(
                    SoftwareIdempotencyRecord.idempotency_key == key
                ))
                await session.commit()

        run_db_sync(cleanup())
