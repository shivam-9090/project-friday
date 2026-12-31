from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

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
)
from friday_core.security import NightOpsPolicy
from friday.night_agent import NightAgent


def test_night_agent_timeline_compressor():
    agent = NightAgent()

    step1 = MissionStep(step_number=1, summary="reproduce bug", status="completed", evidence={"tests": "failed"})
    step2 = MissionStep(step_number=2, summary="apply patch", status="completed", evidence={"files": ["main.py"]})
    step3 = MissionStep(step_number=3, summary="verify test", status="pending")

    timeline = agent.build_compact_timeline([step3, step1, step2])
    assert "Step 1 [✓]: reproduce bug" in timeline
    assert "Step 2 [✓]: apply patch" in timeline
    assert "Step 3 [⏳]: verify test" in timeline


@patch("friday.night_agent.NightAgent._llm")
def test_night_agent_planning(mock_llm):
    mock_llm.return_value = """
    ```json
    {
        "steps": [
            {"number": 1, "summary": "step one summary", "input_context": "input context 1"},
            {"number": 2, "summary": "step two summary", "input_context": "input context 2"}
        ]
    }
    ```
    """

    agent = NightAgent()

    # Setup clean state
    async def clean_db_start():
        from sqlalchemy import delete
        async with async_session_maker() as session:
            await session.execute(delete(MissionStep))
            await session.execute(delete(Mission))
            await session.execute(delete(NightSession))
            await session.commit()
    run_db_sync(clean_db_start())

    session_id = uuid.uuid4()
    mission_id = uuid.uuid4()

    async def run_plan():
        async with async_session_maker() as db:
            ns = NightSession(id=session_id, name="test-session")
            db.add(ns)
            m = Mission(
                id=mission_id,
                session_id=session_id,
                title="Verify plan",
                type="code",
                objective="Run test mission",
                acceptance_criteria=["checks pass"]
            )
            db.add(m)
            await db.commit()

            policy = NightOpsPolicy(["/workspace"], ["read_files"], [])
            success = await agent.plan_mission(db, m, policy)
            return success

    success = run_db_sync(run_plan())
    assert success is True

    # Verify steps in DB
    async def get_steps():
        from sqlalchemy import select
        async with async_session_maker() as db:
            stmt = select(MissionStep).where(MissionStep.mission_id == mission_id).order_by(MissionStep.step_number)
            res = await db.execute(stmt)
            return res.scalars().all()

    steps = run_db_sync(get_steps())
    assert len(steps) == 2
    assert steps[0].step_number == 1
    assert steps[0].summary == "step one summary"
    assert steps[0].input_context == "input context 1"
    assert steps[1].step_number == 2

    # Clean up
    run_db_sync(clean_db_start())


@patch("friday.night_agent.NightAgent._llm")
def test_night_agent_execution_safety(mock_llm):
    # Mock LLM returning tool call that is forbidden
    mock_llm.return_value = '{"tool_name": "github_push", "arguments": {"branch": "main"}}'

    agent = NightAgent()

    async def run_forbidden_check():
        async with async_session_maker() as db:
            m = Mission(id=uuid.uuid4(), session_id=uuid.uuid4(), title="Test m", type="code", objective="Test obj")
            step = MissionStep(id=uuid.uuid4(), mission_id=m.id, step_number=1, summary="run push", input_context="")

            policy = NightOpsPolicy(["/workspace"], ["read_files"], ["github_push"])
            success, msg = await agent.execute_step(db, m, step, policy)
            return success, msg

    success, msg = run_db_sync(run_forbidden_check())
    assert success is False
    assert "forbidden" in msg

    # Mock LLM returning tool call that is allowed but has invalid path
    mock_llm.return_value = '{"tool_name": "write_file", "arguments": {"path": "/etc/passwd", "content": "hack"}}'

    async def run_path_check():
        async with async_session_maker() as db:
            m = Mission(id=uuid.uuid4(), session_id=uuid.uuid4(), title="Test m", type="code", objective="Test obj")
            step = MissionStep(id=uuid.uuid4(), mission_id=m.id, step_number=1, summary="write passwd", input_context="")

            policy = NightOpsPolicy(["/workspace/allowed"], ["write_file"], [])
            success, msg = await agent.execute_step(db, m, step, policy)
            return success, msg

    success, msg = run_db_sync(run_path_check())
    assert success is False
    assert "outside the allowed session workspaces" in msg
