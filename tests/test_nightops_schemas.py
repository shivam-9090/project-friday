from __future__ import annotations

import sys
import datetime as _dt
from pathlib import Path

# Add backend and workspace root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))
sys.path.append(str(ROOT_DIR))

import pytest
import uuid
from friday_core.database import (
    run_db_sync,
    async_session_maker,
    NightSession,
    Mission,
    MissionStep,
    StepAttempt,
    MissionArtifact,
    SystemHealthSample,
    NotificationOutbox,
)


def test_nightops_schemas_relationships():
    # Setup clean state
    async def clean_db_start():
        from friday_core.database import init_db
        await init_db()
        from sqlalchemy import delete
        async with async_session_maker() as session:
            await session.execute(delete(StepAttempt))
            await session.execute(delete(MissionStep))
            await session.execute(delete(MissionArtifact))
            await session.execute(delete(Mission))
            await session.execute(delete(NightSession))
            await session.execute(delete(SystemHealthSample))
            await session.execute(delete(NotificationOutbox))
            await session.commit()
    run_db_sync(clean_db_start())

    session_id = uuid.uuid4()
    mission_id = uuid.uuid4()
    step_id = uuid.uuid4()
    attempt_id = uuid.uuid4()
    artifact_id = uuid.uuid4()

    # 1. Create a NightSession and associated components
    async def create_records():
        async with async_session_maker() as session:
            # Create session
            ns = NightSession(
                id=session_id,
                name="test-night-run",
                status="draft",
                allowed_workspaces=["/home/you/project-friday"],
                capabilities_contract={"allow": ["read_files"]},
                budgets={"runtime_hours": 8}
            )
            session.add(ns)

            # Create mission
            m = Mission(
                id=mission_id,
                session_id=session_id,
                title="Verify schemas",
                type="code",
                status="ready",
                objective="Write standard schema test checks",
                acceptance_criteria=["db compiles"]
            )
            session.add(m)

            # Create step
            step = MissionStep(
                id=step_id,
                mission_id=mission_id,
                step_number=1,
                summary="Initial test step",
                status="pending"
            )
            session.add(step)

            # Create attempt
            att = StepAttempt(
                id=attempt_id,
                step_id=step_id,
                attempt_number=1,
                classification="transient"
            )
            session.add(att)

            # Create artifact
            art = MissionArtifact(
                id=artifact_id,
                mission_id=mission_id,
                path="reports/schema_check.md",
                type="report"
            )
            session.add(art)

            # Create health sample
            sample = SystemHealthSample(
                cpu_load=12.5,
                ram_used_pct=45.2,
                gpu_temp_c=55.0,
                vram_used_mb=2048.0,
                disk_free_gb=120.5
            )
            session.add(sample)

            # Create notification outbox
            outbox = NotificationOutbox(
                title="Session started",
                body="Autonomous loop initialized",
                status="pending"
            )
            session.add(outbox)

            await session.commit()

    run_db_sync(create_records())

    # 2. Query and verify relations
    async def verify_records():
        from sqlalchemy import select
        from sqlalchemy.orm import selectinload
        async with async_session_maker() as session:
            stmt = select(NightSession).where(NightSession.id == session_id).options(
                selectinload(NightSession.missions).selectinload(Mission.steps).selectinload(MissionStep.attempts),
                selectinload(NightSession.missions).selectinload(Mission.artifacts)
            )
            res = await session.execute(stmt)
            ns = res.scalars().first()

            assert ns.name == "test-night-run"
            assert len(ns.missions) == 1

            m = ns.missions[0]
            assert m.id == mission_id
            assert len(m.steps) == 1
            assert len(m.artifacts) == 1

            step = m.steps[0]
            assert step.id == step_id
            assert len(step.attempts) == 1

            att = step.attempts[0]
            assert att.id == attempt_id

            # Verify health sample
            stmt_health = select(SystemHealthSample).order_by(SystemHealthSample.timestamp.desc())
            res_health = await session.execute(stmt_health)
            h = res_health.scalars().first()
            assert h.cpu_load == 12.5
            assert h.gpu_temp_c == 55.0

            # Verify notification
            stmt_outbox = select(NotificationOutbox).where(NotificationOutbox.title == "Session started")
            res_outbox = await session.execute(stmt_outbox)
            o = res_outbox.scalar_one()
            assert o.status == "pending"

    run_db_sync(verify_records())

    # Clean up
    run_db_sync(clean_db_start())
