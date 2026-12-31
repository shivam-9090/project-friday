"""PostgreSQL-backed durable Work Ledger for software operations."""
from __future__ import annotations

import uuid
from datetime import datetime

from .models import SoftwareExecutionEvidence


class WorkLedgerError(RuntimeError):
    def __init__(self, message: str, evidence: SoftwareExecutionEvidence | None = None):
        super().__init__(message)
        self.evidence = evidence


class PostgresWorkLedger:
    def start(self, *, run_id, provider_id, capability_id, operation, workspace, arguments) -> str:
        from friday_core.database import SoftwareExecutionRecord, async_session_maker, run_db_sync
        record_id = uuid.uuid4()

        async def write():
            async with async_session_maker() as session:
                session.add(SoftwareExecutionRecord(
                    id=record_id, run_id=run_id, provider_id=provider_id,
                    capability_id=capability_id, operation=operation,
                    workspace=str(workspace), arguments=arguments, status="started",
                ))
                await session.commit()
        try:
            run_db_sync(write())
        except Exception as exc:
            raise WorkLedgerError(f"could not create Work Ledger entry: {exc}") from exc
        return str(record_id)

    def complete(self, ledger_id: str, evidence: SoftwareExecutionEvidence) -> None:
        from friday_core.database import SoftwareExecutionRecord, async_session_maker, run_db_sync
        from sqlalchemy import select

        async def write():
            async with async_session_maker() as session:
                result = await session.execute(select(SoftwareExecutionRecord).where(
                    SoftwareExecutionRecord.id == uuid.UUID(ledger_id)
                ))
                record = result.scalar_one()
                record.status = "completed" if evidence.success else "failed"
                record.verified = evidence.verified
                record.evidence = evidence.model_dump(mode="json")
                record.error = evidence.error
                record.completed_at = datetime.utcnow()
                await session.commit()
        try:
            run_db_sync(write())
        except Exception as exc:
            raise WorkLedgerError(f"operation finished but Work Ledger update failed: {exc}", evidence) from exc

    def fail(self, ledger_id: str, error: str) -> None:
        from friday_core.database import SoftwareExecutionRecord, async_session_maker, run_db_sync
        from sqlalchemy import select

        async def write():
            async with async_session_maker() as session:
                result = await session.execute(select(SoftwareExecutionRecord).where(
                    SoftwareExecutionRecord.id == uuid.UUID(ledger_id)
                ))
                record = result.scalar_one()
                record.status = "failed"
                record.error = error
                record.completed_at = datetime.utcnow()
                await session.commit()
        run_db_sync(write())
