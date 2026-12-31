from __future__ import annotations

import asyncio
import sys
import uuid
from pathlib import Path

# Add backend and workspace root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))
sys.path.append(str(ROOT_DIR))

import httpx

from apps.api.main import app
from friday_core.database import run_db_sync, async_session_maker, NightSession, Mission


def test_nightops_api_endpoints():
    # Clean DB first
    async def clean_db_start():
        from sqlalchemy import delete
        async with async_session_maker() as session:
            await session.execute(delete(Mission))
            await session.execute(delete(NightSession))
            await session.commit()
    run_db_sync(clean_db_start())

    from friday_core.config import settings
    settings.allow_non_tailscale = True

    async def exercise_api():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Create session
            payload_session = {
                "name": "api-night-session",
                "allowed_workspaces": ["/workspace"],
                "capabilities_contract": {"allow": ["read_files"]},
                "budgets": {"runtime_hours": 6}
            }
            r = await client.post("/night/sessions", json=payload_session)
            assert r.status_code == 200
            res = r.json()
            assert res["status"] == "success"
            session_id = res["session_id"]
            assert uuid.UUID(session_id)

            # 2. Create mission
            payload_mission = {
                "title": "API Verification task",
                "type": "research",
                "priority": 5,
                "objective": "Verify endpoints return correct values",
                "acceptance_criteria": ["endpoint returned 200"]
            }
            r = await client.post(f"/night/sessions/{session_id}/missions", json=payload_mission)
            assert r.status_code == 200
            res = r.json()
            assert res["status"] == "success"
            mission_id = res["mission_id"]
            assert uuid.UUID(mission_id)

            # 3. Start session
            r = await client.post(f"/night/sessions/{session_id}/start")
            assert r.status_code == 200

            # 4. Get session status
            r = await client.get(f"/night/sessions/{session_id}")
            assert r.status_code == 200
            res = r.json()
            assert res["status"] == "running"
            assert len(res["missions"]) == 1
            assert res["missions"][0]["id"] == mission_id

            # 5. Pause session
            r = await client.post(f"/night/sessions/{session_id}/pause")
            assert r.status_code == 200

            # Get status again -> should be paused
            r = await client.get(f"/night/sessions/{session_id}")
            assert r.json()["status"] == "paused"

            # 6. Get report
            r = await client.get(f"/night/sessions/{session_id}/report")
            assert r.status_code == 200
            assert "report_markdown" in r.json()
            assert "Missions Summary" in r.json()["report_markdown"]

    asyncio.run(exercise_api())

    # Clean up DB
    run_db_sync(clean_db_start())
