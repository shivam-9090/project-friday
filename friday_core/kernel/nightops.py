from __future__ import annotations

import datetime
import uuid
from typing import Optional
from sqlalchemy import select, update, and_, or_
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from friday_core.database import NightSession, Mission, MissionStep, StepAttempt, NotificationOutbox


class NightOpsCoordinator:
    """Manages lease states, heartbeats, checkpoints, and recovery of crashed/hung missions."""

    def __init__(self, process_id: Optional[str] = None):
        self.process_id = process_id or f"coordinator-{uuid.uuid4().hex[:8]}"

    async def acquire_mission_lease(
        self,
        session: AsyncSession,
        lease_duration_seconds: int = 300
    ) -> Optional[Mission]:
        """Lease the highest-priority eligible mission.

        A mission is eligible when it is unleased, when its lease has expired
        (the previous owner died), or when THIS process already owns it — the
        loop runs one bounded step per tick, so the owner must be able to pick
        its own mission back up on the next tick without waiting out its lease.
        """
        now = datetime.datetime.utcnow()
        expire_boundary = now + datetime.timedelta(seconds=lease_duration_seconds)

        # 1. Query for eligible ready missions (priority desc)
        # Or running/verifying missions whose leases have expired
        eligible = or_(
            Mission.lease_expires_at.is_(None),
            Mission.lease_expires_at < now,
            Mission.lease_owner == self.process_id,
        )
        stmt = (
            select(Mission)
            .where(
                and_(
                    Mission.status.in_(["ready", "running", "verifying"]),
                    eligible,
                )
            )
            .order_by(Mission.priority.desc(), Mission.created_at.asc())
            .options(
                selectinload(Mission.steps).selectinload(MissionStep.attempts),
                selectinload(Mission.artifacts)
            )
        )

        res = await session.execute(stmt)
        missions = res.scalars().all()

        for m in missions:
            # Atomic check-and-update update query to acquire lock
            stmt_update = (
                update(Mission)
                .where(
                    and_(
                        Mission.id == m.id,
                        or_(
                            Mission.lease_expires_at.is_(None),
                            Mission.lease_expires_at < now,
                            Mission.lease_owner == self.process_id,
                        )
                    )
                )
                .values(
                    lease_owner=self.process_id,
                    lease_expires_at=expire_boundary,
                    status="running"
                )
            )
            up_res = await session.execute(stmt_update)
            if up_res.rowcount > 0:
                # Successfully acquired lease! Let's refresh and return
                m.lease_owner = self.process_id
                m.lease_expires_at = expire_boundary
                m.status = "running"
                return m

        return None

    async def heartbeat_mission(
        self,
        session: AsyncSession,
        mission_id: uuid.UUID,
        lease_duration_seconds: int = 300
    ) -> bool:
        """Extends the lease expiration time to prevent other executors from claiming it."""
        now = datetime.datetime.utcnow()
        expire_boundary = now + datetime.timedelta(seconds=lease_duration_seconds)

        stmt = (
            update(Mission)
            .where(
                and_(
                    Mission.id == mission_id,
                    Mission.lease_owner == self.process_id
                )
            )
            .values(lease_expires_at=expire_boundary)
        )
        res = await session.execute(stmt)
        return res.rowcount > 0

    async def release_mission_lease(
        self,
        session: AsyncSession,
        mission_id: uuid.UUID,
        final_status: str
    ) -> bool:
        """Releases the lease and updates final mission execution status."""
        stmt = (
            update(Mission)
            .where(
                and_(
                    Mission.id == mission_id,
                    Mission.lease_owner == self.process_id
                )
            )
            .values(
                lease_owner=None,
                lease_expires_at=None,
                status=final_status
            )
        )
        res = await session.execute(stmt)
        return res.rowcount > 0

    async def reclaim_expired_leases(
        self,
        session: AsyncSession,
        max_attempts_per_step: int = 4
    ) -> int:
        """Finds active missions with expired heartbeats and marks them for recovery or failure."""
        now = datetime.datetime.utcnow()

        stmt = (
            select(Mission)
            .where(
                and_(
                    Mission.status.in_(["running", "verifying"]),
                    Mission.lease_expires_at < now
                )
            )
            .options(selectinload(Mission.steps))
        )
        res = await session.execute(stmt)
        expired_missions = res.scalars().all()

        reclaimed_count = 0
        for m in expired_missions:
            # Check step budget or retry thresholds
            m.current_attempt += 1
            if m.current_attempt >= max_attempts_per_step:
                m.status = "failed"
            else:
                m.status = "ready"

            # Record lease incident notification
            outbox = NotificationOutbox(
                title=f"Mission Heartbeat Expired",
                body=f"Mission '{m.title}' lease expired at {m.lease_expires_at}. Status reset to {m.status}.",
                status="pending"
            )
            session.add(outbox)

            m.lease_owner = None
            m.lease_expires_at = None
            reclaimed_count += 1

        await session.commit()
        return reclaimed_count
