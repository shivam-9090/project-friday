"""Durable idempotency claims for Local Software Fabric operations."""
from __future__ import annotations

import datetime
import threading
from dataclasses import dataclass
from typing import Any, Literal, Protocol


@dataclass(frozen=True)
class IdempotencyClaim:
    status: Literal["claimed", "replay"]
    evidence: dict[str, Any] | None = None


class IdempotencyConflictError(RuntimeError):
    pass


class IdempotencyInProgressError(RuntimeError):
    pass


class IdempotencyStore(Protocol):
    def claim(
        self,
        *,
        key: str,
        fingerprint: str,
        provider_id: str,
        capability_id: str,
        run_id: str,
        lease_seconds: int,
    ) -> IdempotencyClaim: ...

    def complete(self, key: str, run_id: str, evidence: dict[str, Any]) -> None: ...

    def fail(self, key: str, run_id: str, error: str) -> None: ...


@dataclass
class _MemoryRecord:
    fingerprint: str
    provider_id: str
    capability_id: str
    owner_run_id: str
    status: str
    lease_expires_at: datetime.datetime
    evidence: dict[str, Any] | None = None
    error: str | None = None
    claim_count: int = 1


class InMemoryIdempotencyStore:
    """Process-local implementation used by deterministic tests and small tools."""

    def __init__(self, now=lambda: datetime.datetime.utcnow()):
        self._now = now
        self._lock = threading.RLock()
        self._records: dict[str, _MemoryRecord] = {}

    def claim(
        self,
        *,
        key: str,
        fingerprint: str,
        provider_id: str,
        capability_id: str,
        run_id: str,
        lease_seconds: int,
    ) -> IdempotencyClaim:
        with self._lock:
            now = self._now()
            record = self._records.get(key)
            if record is None:
                self._records[key] = _MemoryRecord(
                    fingerprint=fingerprint,
                    provider_id=provider_id,
                    capability_id=capability_id,
                    owner_run_id=run_id,
                    status="in_progress",
                    lease_expires_at=now + datetime.timedelta(seconds=lease_seconds),
                )
                return IdempotencyClaim("claimed")
            if record.fingerprint != fingerprint:
                raise IdempotencyConflictError(
                    f"idempotency key {key!r} was already used for a different request"
                )
            if record.status == "completed" and record.evidence is not None:
                return IdempotencyClaim("replay", dict(record.evidence))
            if record.status == "in_progress" and record.lease_expires_at > now:
                raise IdempotencyInProgressError(
                    f"idempotent operation is already in progress: {key}"
                )
            record.owner_run_id = run_id
            record.status = "in_progress"
            record.lease_expires_at = now + datetime.timedelta(seconds=lease_seconds)
            record.error = None
            record.claim_count += 1
            return IdempotencyClaim("claimed")

    def complete(self, key: str, run_id: str, evidence: dict[str, Any]) -> None:
        with self._lock:
            record = self._records[key]
            if record.owner_run_id != run_id:
                raise IdempotencyConflictError("idempotency claim owner changed before completion")
            record.status = "completed"
            record.evidence = dict(evidence)
            record.error = None

    def fail(self, key: str, run_id: str, error: str) -> None:
        with self._lock:
            record = self._records.get(key)
            if record is None or record.owner_run_id != run_id:
                return
            record.status = "failed"
            record.error = error


class PostgresIdempotencyStore:
    """Cross-process claim store backed by PostgreSQL row locks."""

    def claim(
        self,
        *,
        key: str,
        fingerprint: str,
        provider_id: str,
        capability_id: str,
        run_id: str,
        lease_seconds: int,
    ) -> IdempotencyClaim:
        from friday_core.database import (
            SoftwareIdempotencyRecord,
            async_session_maker,
            run_db_sync,
        )
        from sqlalchemy import select
        from sqlalchemy.dialects.postgresql import insert

        async def write() -> IdempotencyClaim:
            now = datetime.datetime.utcnow()
            lease_expires_at = now + datetime.timedelta(seconds=lease_seconds)
            async with async_session_maker() as session:
                create = insert(SoftwareIdempotencyRecord).values(
                    idempotency_key=key,
                    request_fingerprint=fingerprint,
                    provider_id=provider_id,
                    capability_id=capability_id,
                    owner_run_id=run_id,
                    status="in_progress",
                    claim_count=1,
                    lease_expires_at=lease_expires_at,
                ).on_conflict_do_nothing(
                    index_elements=["idempotency_key"]
                ).returning(SoftwareIdempotencyRecord.idempotency_key)
                inserted = (await session.execute(create)).scalar_one_or_none() is not None
                record = (await session.execute(
                    select(SoftwareIdempotencyRecord)
                    .where(SoftwareIdempotencyRecord.idempotency_key == key)
                    .with_for_update()
                )).scalar_one()
                if record.request_fingerprint != fingerprint:
                    raise IdempotencyConflictError(
                        f"idempotency key {key!r} was already used for a different request"
                    )
                if inserted:
                    await session.commit()
                    return IdempotencyClaim("claimed")
                if record.status == "completed" and record.evidence is not None:
                    evidence = dict(record.evidence)
                    await session.commit()
                    return IdempotencyClaim("replay", evidence)
                if record.status == "in_progress" and record.lease_expires_at > now:
                    raise IdempotencyInProgressError(
                        f"idempotent operation is already in progress: {key}"
                    )
                record.owner_run_id = run_id
                record.status = "in_progress"
                record.lease_expires_at = lease_expires_at
                record.error = None
                record.claim_count += 1
                await session.commit()
                return IdempotencyClaim("claimed")

        return run_db_sync(write())

    def complete(self, key: str, run_id: str, evidence: dict[str, Any]) -> None:
        self._update(key, run_id, status="completed", evidence=evidence, error=None)

    def fail(self, key: str, run_id: str, error: str) -> None:
        self._update(key, run_id, status="failed", evidence=None, error=error)

    @staticmethod
    def _update(
        key: str,
        run_id: str,
        *,
        status: str,
        evidence: dict[str, Any] | None,
        error: str | None,
    ) -> None:
        from friday_core.database import (
            SoftwareIdempotencyRecord,
            async_session_maker,
            run_db_sync,
        )
        from sqlalchemy import select

        async def write() -> None:
            async with async_session_maker() as session:
                record = (await session.execute(
                    select(SoftwareIdempotencyRecord)
                    .where(SoftwareIdempotencyRecord.idempotency_key == key)
                    .with_for_update()
                )).scalar_one()
                if record.owner_run_id != run_id:
                    raise IdempotencyConflictError(
                        "idempotency claim owner changed before finalization"
                    )
                record.status = status
                record.evidence = evidence
                record.error = error
                record.updated_at = datetime.datetime.utcnow()
                await session.commit()

        run_db_sync(write())
