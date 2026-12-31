from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

# Add backend and workspace root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))
sys.path.append(str(ROOT_DIR))

import pytest
from friday_core.database import run_db_sync, async_session_maker, NightSession
from friday.tools import ToolRegistry


def test_nightops_tools_registered():
    cfg = MagicMock()
    cfg.tools.auto_approve_r3 = False
    cfg.tools.sandbox_dir = "~/friday-sandbox"

    chief = MagicMock()
    registry = ToolRegistry(cfg, chief=chief)

    # Verify both tools are registered
    schemas = registry.schemas()
    names = [s["function"]["name"] for s in schemas]

    assert "start_nightops" in names
    assert "get_nightops_report" in names


def test_nightops_tools_execution():
    # Setup clean state
    async def clean_db_start():
        from sqlalchemy import delete
        async with async_session_maker() as session:
            await session.execute(delete(NightSession))
            await session.commit()
    run_db_sync(clean_db_start())

    cfg = MagicMock()
    cfg._root = str(ROOT_DIR)
    cfg.tools.auto_approve_r3 = False
    cfg.tools.sandbox_dir = "~/friday-sandbox"
    cfg.chief.dir = "../agenda"

    # Setup mock Chief
    from friday.chief import Chief
    chief = Chief(cfg)

    registry = ToolRegistry(cfg, chief=chief)

    # 1. Trigger start_nightops
    res_start = registry.call("start_nightops", {})
    assert "started NightOps session" in res_start

    # Verify session was created in DB
    async def get_sessions():
        from sqlalchemy import select
        async with async_session_maker() as session:
            stmt = select(NightSession)
            res = await session.execute(stmt)
            return res.scalars().all()

    sessions = run_db_sync(get_sessions())
    assert len(sessions) == 1
    assert sessions[0].status == "running"

    # 2. Trigger get_nightops_report
    res_report = registry.call("get_nightops_report", {})
    assert "status is running" in res_report

    # Clean up
    run_db_sync(clean_db_start())
