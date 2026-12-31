from __future__ import annotations

import sys
import uuid
import datetime
from pathlib import Path
from unittest.mock import MagicMock

# Add apps/api and workspace root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "apps/api"))
sys.path.append(str(ROOT_DIR))

import pytest
from friday_core.database import run_db_sync, async_session_maker, StructuredMemory
from apps.api.main import (
    get_dashboard_memories,
    create_dashboard_memory,
    update_dashboard_memory,
    delete_dashboard_memory,
    export_dashboard_memories,
    MemoryCreateRequest,
    MemoryUpdateRequest
)


def test_memory_controls_workflow():
    # Setup clean state helper
    async def clean_db():
        from sqlalchemy import delete
        async with async_session_maker() as session:
            await session.execute(delete(StructuredMemory))
            await session.commit()
    run_db_sync(clean_db())

    # 1. Create a memory via POST
    async def run_create():
        req = MemoryCreateRequest(key="test.pref", value="User prefers dark theme")
        async with async_session_maker() as session:
            return await create_dashboard_memory(req, current_device=None, db=session)

    res_create = run_db_sync(run_create())
    assert res_create["status"] == "success"
    memory_id = res_create["id"]
    assert memory_id is not None

    # Verify created defaults in DB
    async def verify_db_created():
        from sqlalchemy import select
        async with async_session_maker() as session:
            stmt = select(StructuredMemory).where(StructuredMemory.id == uuid.UUID(memory_id))
            res = await session.execute(stmt)
            mem = res.scalar_one_or_none()
            assert mem is not None
            assert mem.key == "test.pref"
            assert mem.value == "User prefers dark theme"
            assert mem.status == "active"
            assert mem.approved is True
            assert mem.explicit is True

    run_db_sync(verify_db_created())

    # 2. Update memory via PUT
    async def run_update():
        req = MemoryUpdateRequest(key="test.pref.updated", value="User prefers light theme now", status="active", approved=True)
        async with async_session_maker() as session:
            return await update_dashboard_memory(memory_id, req, current_device=None, db=session)

    res_update = run_db_sync(run_update())
    assert res_update["status"] == "success"

    # Verify update in DB (and verify embedding got re-calculated since value changed)
    async def verify_db_updated():
        from sqlalchemy import select
        async with async_session_maker() as session:
            stmt = select(StructuredMemory).where(StructuredMemory.id == uuid.UUID(memory_id))
            res = await session.execute(stmt)
            mem = res.scalar_one_or_none()
            assert mem is not None
            assert mem.key == "test.pref.updated"
            assert mem.value == "User prefers light theme now"
            # Verify embedding is a valid array of floats
            assert mem.embedding is not None
            assert len(mem.embedding) == 384

    run_db_sync(verify_db_updated())

    # 3. Soft Delete memory (default status='archived')
    async def run_soft_delete():
        async with async_session_maker() as session:
            return await delete_dashboard_memory(memory_id, hard=False, current_device=None, db=session)

    res_soft_delete = run_db_sync(run_soft_delete())
    assert res_soft_delete["status"] == "success"

    # Verify soft-deleted in DB
    async def verify_db_soft_deleted():
        from sqlalchemy import select
        async with async_session_maker() as session:
            stmt = select(StructuredMemory).where(StructuredMemory.id == uuid.UUID(memory_id))
            res = await session.execute(stmt)
            mem = res.scalar_one_or_none()
            assert mem is not None
            assert mem.status == "archived"

    run_db_sync(verify_db_soft_deleted())

    # 4. Verify status filtering in GET /api/dashboard/memories
    # With include_archived=False (default): should NOT return the memory
    async def run_get_filtered():
        async with async_session_maker() as session:
            return await get_dashboard_memories(q=None, include_archived=False, current_device=None, db=session)

    res_get_filtered = run_db_sync(run_get_filtered())
    assert len(res_get_filtered) == 0

    # With include_archived=True: should return the memory
    async def run_get_all():
        async with async_session_maker() as session:
            return await get_dashboard_memories(q=None, include_archived=True, current_device=None, db=session)

    res_get_all = run_db_sync(run_get_all())
    assert len(res_get_all) == 1
    assert res_get_all[0]["id"] == memory_id
    assert res_get_all[0]["status"] == "archived"

    # 5. Verify Export GET /api/dashboard/memories/export
    async def run_export():
        async with async_session_maker() as session:
            response = await export_dashboard_memories(current_device=None, db=session)
            assert response.headers["Content-Disposition"] == "attachment; filename=friday_memories_export.json"
            import json
            data = json.loads(response.body.decode())
            assert len(data) == 1
            assert data[0]["id"] == memory_id
            assert data[0]["key"] == "test.pref.updated"
            assert data[0]["status"] == "archived"

    run_db_sync(run_export())

    # 6. Hard Delete memory (hard=True)
    async def run_hard_delete():
        async with async_session_maker() as session:
            return await delete_dashboard_memory(memory_id, hard=True, current_device=None, db=session)

    res_hard_delete = run_db_sync(run_hard_delete())
    assert res_hard_delete["status"] == "success"

    # Verify deleted completely in DB
    async def verify_db_hard_deleted():
        from sqlalchemy import select
        async with async_session_maker() as session:
            stmt = select(StructuredMemory).where(StructuredMemory.id == uuid.UUID(memory_id))
            res = await session.execute(stmt)
            mem = res.scalar_one_or_none()
            assert mem is None

    run_db_sync(verify_db_hard_deleted())


def test_editing_candidate_memory_does_not_approve_it():
    async def scenario():
        from sqlalchemy import delete
        async with async_session_maker() as session:
            await session.execute(delete(StructuredMemory))
            candidate = StructuredMemory(
                key="candidate.fact",
                value="Needs operator review",
                embedding=[0.0] * 384,
                explicit=False,
                approved=False,
                status="candidate",
            )
            session.add(candidate)
            await session.commit()
            memory_id = str(candidate.id)

        async with async_session_maker() as session:
            await update_dashboard_memory(
                memory_id,
                MemoryUpdateRequest(key="candidate.fact.edited", value="Needs operator review"),
                current_device=None,
                db=session,
            )

        async with async_session_maker() as session:
            saved = await session.get(StructuredMemory, uuid.UUID(memory_id))
            assert saved.status == "candidate"
            assert saved.approved is False
            assert saved.key == "candidate.fact.edited"

    run_db_sync(scenario())
