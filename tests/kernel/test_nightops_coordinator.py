from __future__ import annotations

import sys
import datetime as _dt
from pathlib import Path

# Add backend and workspace root to path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT_DIR / "backend"))
sys.path.append(str(ROOT_DIR))

import pytest
import uuid
from friday_core.database import (
    run_db_sync,
    async_session_maker,
    NightSession,
    Mission,
    NotificationOutbox,
)
from friday_core.kernel.nightops import NightOpsCoordinator


def test_nightops_coordinator_lease_and_recovery():
    coordinator = NightOpsCoordinator(process_id="test-worker")

    # Setup clean state
    async def clean_db_start():
        from sqlalchemy import delete
        async with async_session_maker() as session:
            await session.execute(delete(Mission))
            await session.execute(delete(NightSession))
            await session.execute(delete(NotificationOutbox))
            await session.commit()
    run_db_sync(clean_db_start())

    session_id = uuid.uuid4()
    mission_id_1 = uuid.uuid4()
    mission_id_2 = uuid.uuid4()

    # 1. Create a NightSession and two missions
    async def create_records():
        async with async_session_maker() as session:
            ns = NightSession(
                id=session_id,
                name="coordinator-run",
                status="running"
            )
            session.add(ns)

            # High priority mission
            m1 = Mission(
                id=mission_id_1,
                session_id=session_id,
                title="Priority 10 Mission",
                type="code",
                status="ready",
                priority=10,
                objective="Run test mission"
            )
            session.add(m1)

            # Low priority mission
            m2 = Mission(
                id=mission_id_2,
                session_id=session_id,
                title="Priority 1 Mission",
                type="code",
                status="ready",
                priority=1,
                objective="Run test mission low priority"
            )
            session.add(m2)

            await session.commit()

    run_db_sync(create_records())

    # 2. Acquire lease -> should pick the high priority mission (m1) first!
    async def run_lease():
        async with async_session_maker() as session:
            m = await coordinator.acquire_mission_lease(session)
            await session.commit()
            return m

    m = run_db_sync(run_lease())
    assert m is not None
    assert m.id == mission_id_1
    assert m.lease_owner == "test-worker"
    assert m.status == "running"

    # 3. Heartbeat lease
    async def run_heartbeat():
        async with async_session_maker() as session:
            success = await coordinator.heartbeat_mission(session, mission_id_1)
            await session.commit()
            return success

    success = run_db_sync(run_heartbeat())
    assert success is True

    # 4. Simulate a crashed lease (lease expiry time in the past)
    async def force_expiry():
        from sqlalchemy import update
        async with async_session_maker() as session:
            stmt = (
                update(Mission)
                .where(Mission.id == mission_id_1)
                .values(lease_expires_at=_dt.datetime.utcnow() - _dt.timedelta(minutes=10))
            )
            await session.execute(stmt)
            await session.commit()

    run_db_sync(force_expiry())

    # 5. Reclaim expired leases
    async def run_reclaim():
        async with async_session_maker() as session:
            count = await coordinator.reclaim_expired_leases(session, max_attempts_per_step=3)
            return count

    reclaim_count = run_db_sync(run_reclaim())
    assert reclaim_count == 1

    # Verify status in DB is reset to 'ready' (attempt count = 1, budget = 3)
    async def get_mission(mid):
        from sqlalchemy import select
        async with async_session_maker() as session:
            stmt = select(Mission).where(Mission.id == mid)
            res = await session.execute(stmt)
            return res.scalar_one()

    m1_after = run_db_sync(get_mission(mission_id_1))
    assert m1_after.status == "ready"
    assert m1_after.lease_owner is None
    assert m1_after.lease_expires_at is None
    assert m1_after.current_attempt == 1

    # 6. Force attempt count to exceed budget (simulate persistent failures)
    async def force_attempt_exhaust():
        from sqlalchemy import update
        async with async_session_maker() as session:
            stmt = (
                update(Mission)
                .where(Mission.id == mission_id_1)
                .values(
                    status="running",
                    current_attempt=2, # next increment will hit limit of 3
                    lease_expires_at=_dt.datetime.utcnow() - _dt.timedelta(minutes=10)
                )
            )
            await session.execute(stmt)
            await session.commit()

    run_db_sync(force_attempt_exhaust())

    # Reclaim again
    reclaim_count = run_db_sync(run_reclaim())
    assert reclaim_count == 1

    m1_final = run_db_sync(get_mission(mission_id_1))
    assert m1_final.status == "failed"
    assert m1_final.current_attempt == 3

    # Clean up
    run_db_sync(clean_db_start())
