from __future__ import annotations

import sys
import os
import uuid
import datetime
from pathlib import Path

# Add backend and root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))
sys.path.append(str(ROOT_DIR))

from friday_core.database import (
    run_db_sync,
    async_session_maker,
    init_db,
    NightSession,
    Mission,
    MissionStep,
    StepAttempt,
    MissionArtifact,
    SystemHealthSample,
    NotificationOutbox
)
from friday_core.kernel.nightops import NightOpsCoordinator
from friday_core.security import NightOpsPolicy
from friday.runners import GitWorktreeManager, DevServiceHealthGuardian


async def run_simulation():
    print("--- STARTING NIGHTOPS SIMULATION ---")
    await init_db()

    # Clear old simulation data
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
    print("Database cleared.")

    session_id = uuid.uuid4()
    policy = NightOpsPolicy(
        allowed_workspaces=[str(ROOT_DIR)],
        allowed_caps=["read_files", "write_files", "run_tests"],
        forbidden_caps=["github_push"]
    )

    # 1. Create a NightSession
    async with async_session_maker() as session:
        ns = NightSession(
            id=session_id,
            name="simulated-night-run",
            status="draft",
            allowed_workspaces=[str(ROOT_DIR)],
            capabilities_contract={"allow": ["read_files", "write_files", "run_tests"]},
            budgets={"runtime_hours": 8}
        )
        session.add(ns)
        await session.commit()
    print(f"Created NightSession: {session_id}")

    # 2. Add two missions to the session
    m1_id = uuid.uuid4()
    m2_id = uuid.uuid4()
    async with async_session_maker() as session:
        m1 = Mission(
            id=m1_id,
            session_id=session_id,
            title="Auto Code Fix Mission",
            type="code",
            status="ready",
            priority=10,
            objective="Fix spelling in mock readme file",
            acceptance_criteria=["spelling check passes"]
        )
        m2 = Mission(
            id=m2_id,
            session_id=session_id,
            title="Database Health check",
            type="health_audit",
            status="ready",
            priority=5,
            objective="Audit PostgreSQL and Redis services",
            acceptance_criteria=["services responsive"]
        )
        session.add(m1)
        session.add(m2)
        await session.commit()
    print("Added Code and Health Audit Missions.")

    # 3. Initialize Coordinator and lease missions
    coord = NightOpsCoordinator(process_id="sim-worker-1")

    # Cycle 1: Process highest priority mission (m1)
    async with async_session_maker() as session:
        leased_m = await coord.acquire_mission_lease(session)
        await session.commit()

    if not leased_m or leased_m.id != m1_id:
        raise AssertionError(f"Expected to lease mission 1, got: {leased_m}")
    print(f"Successfully leased highest-priority mission: {leased_m.title}")

    # Simulate steps generation for m1
    async with async_session_maker() as session:
        s1 = MissionStep(
            mission_id=m1_id,
            step_number=1,
            summary="Create Git Worktree",
            status="pending"
        )
        s2 = MissionStep(
            mission_id=m1_id,
            step_number=2,
            summary="Write README edit",
            status="pending"
        )
        session.add(s1)
        session.add(s2)
        await session.commit()
    print("Generated steps for Mission 1.")

    # Simulate executing step 1: create worktree
    wt_manager = GitWorktreeManager(sandbox_dir=str(ROOT_DIR / "sandbox" / "sim-worktrees"))
    proj_path, branch = wt_manager.create_worktree(str(ROOT_DIR), "Spelling Fix Task")
    print(f"Created worktree at: {proj_path}, branch: {branch}")

    async with async_session_maker() as session:
        # Update step 1 as completed
        from sqlalchemy import update
        await session.execute(
            update(MissionStep)
            .where(MissionStep.mission_id == m1_id, MissionStep.step_number == 1)
            .values(status="completed", completed_at=datetime.datetime.utcnow(), evidence={"worktree_path": proj_path})
        )
        # Update step 2: write files
        readme_file = Path(proj_path) / "README.md"
        readme_file.write_text("# Mock README\nFixed spelling here.", encoding="utf-8")

        await session.execute(
            update(MissionStep)
            .where(MissionStep.mission_id == m1_id, MissionStep.step_number == 2)
            .values(status="completed", completed_at=datetime.datetime.utcnow(), evidence={"file_modified": "README.md"})
        )
        await session.commit()
    print("Executed step 1 & 2 in worktree.")

    # Cleanup worktree
    wt_manager.remove_worktree(str(ROOT_DIR), proj_path, branch)
    print("Cleaned up worktree.")

    # Release lease on Mission 1 as completed
    async with async_session_maker() as session:
        released = await coord.release_mission_lease(session, m1_id, "completed")
        await session.commit()
    print(f"Released Mission 1 lease. Status updated in DB: {released}")

    # Cycle 2: Process database health audit mission (m2)
    async with async_session_maker() as session:
        leased_m2 = await coord.acquire_mission_lease(session)
        await session.commit()

    if not leased_m2 or leased_m2.id != m2_id:
        raise AssertionError(f"Expected to lease mission 2, got: {leased_m2}")
    print(f"Successfully leased second mission: {leased_m2.title}")

    # Simulate steps generation for m2
    async with async_session_maker() as session:
        hs = MissionStep(
            mission_id=m2_id,
            step_number=1,
            summary="Verify system services health",
            status="pending"
        )
        session.add(hs)
        await session.commit()

    # Execute health audits
    # We will use mock playbooks to simulate verification
    playbooks = {
        "postgres": {"check": "true", "restart": "true", "max_restarts": 2},
        "redis": {"check": "true", "restart": "true", "max_restarts": 2}
    }
    guardian = DevServiceHealthGuardian(playbooks=playbooks)
    pg_ok = guardian.check_service_health("postgres")
    redis_ok = guardian.check_service_health("redis")

    async with async_session_maker() as session:
        await session.execute(
            update(MissionStep)
            .where(MissionStep.mission_id == m2_id, MissionStep.step_number == 1)
            .values(
                status="completed",
                completed_at=datetime.datetime.utcnow(),
                evidence={"postgres_healthy": pg_ok, "redis_healthy": redis_ok}
            )
        )
        await session.commit()
    print(f"Health checks results: Postgres={pg_ok}, Redis={redis_ok}")

    # Release lease on Mission 2 as completed
    async with async_session_maker() as session:
        await coord.release_mission_lease(session, m2_id, "completed")
        # Update session status
        await session.execute(
            update(NightSession)
            .where(NightSession.id == session_id)
            .values(status="completed")
        )
        await session.commit()
    print("Released Mission 2 lease and completed NightSession.")

    # 4. Generate final report
    from sqlalchemy import select
    from sqlalchemy.orm import selectinload
    async with async_session_maker() as session:
        stmt = select(NightSession).where(NightSession.id == session_id).options(
            selectinload(NightSession.missions).selectinload(Mission.steps)
        )
        res = await session.execute(stmt)
        ns_report = res.scalars().first()

    print("\n--- SIMULATION REPORT ---")
    print(f"Session Name: {ns_report.name}")
    print(f"Session Status: {ns_report.status}")
    print("Missions Run:")
    for m in ns_report.missions:
        print(f"  - Mission: {m.title} ({m.status})")
        for step in m.steps:
            print(f"    * Step {step.step_number}: {step.summary} ({step.status})")
            print(f"      Evidence: {step.evidence}")

    print("\n--- SIMULATION SUCCESSFUL ---")


if __name__ == "__main__":
    run_db_sync(run_simulation())
