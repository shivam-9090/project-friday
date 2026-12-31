from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

# Add backend and workspace root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))
sys.path.append(str(ROOT_DIR))

import pytest
from friday_core.database import run_db_sync, async_session_maker, Reminder
from backend.friday.backup import backup_db, restore_db

def test_db_backup_and_restore_flow():
    # Setup clean state
    async def clean_db_start():
        from sqlalchemy import delete
        async with async_session_maker() as session:
            await session.execute(delete(Reminder))
            await session.commit()
    run_db_sync(clean_db_start())
    
    # 1. Insert a mock reminder
    rem_id = uuid.uuid4()
    async def insert_reminder():
        async with async_session_maker() as session:
            r = Reminder(
                id=rem_id,
                text="test backup reminder",
                target_time=datetime.datetime.utcnow(),
                timezone="Asia/Kolkata",
                misfire_policy="run_late"
            )
            session.add(r)
            await session.commit()
            
    # We need datetime imported
    import datetime
    run_db_sync(insert_reminder())
    
    # Verify it exists
    async def get_reminder():
        from sqlalchemy import select
        async with async_session_maker() as session:
            stmt = select(Reminder).where(Reminder.id == rem_id)
            res = await session.execute(stmt)
            return res.scalar_one_or_none()
            
    r_initial = run_db_sync(get_reminder())
    assert r_initial is not None
    assert r_initial.text == "test backup reminder"
    
    # 2. Backup database
    backup_file = str(ROOT_DIR / "test_run_backup.sql")
    backup_db(backup_file)
    assert os.path.exists(backup_file)
    assert os.path.getsize(backup_file) > 0
    
    # 3. Delete the reminder from DB
    async def delete_reminder():
        from sqlalchemy import delete
        async with async_session_maker() as session:
            await session.execute(delete(Reminder).where(Reminder.id == rem_id))
            await session.commit()
    run_db_sync(delete_reminder())
    
    # Verify it is gone
    r_deleted = run_db_sync(get_reminder())
    assert r_deleted is None
    
    # 4. Restore database
    restore_db(backup_file)
    
    # Verify the reminder has been restored!
    r_restored = run_db_sync(get_reminder())
    assert r_restored is not None
    assert r_restored.text == "test backup reminder"
    assert r_restored.id == rem_id
    
    # Clean up files and records
    if os.path.exists(backup_file):
        os.remove(backup_file)
        
    run_db_sync(clean_db_start())
