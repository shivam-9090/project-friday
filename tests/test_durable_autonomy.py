from __future__ import annotations

import sys
import datetime as _dt
from pathlib import Path
from unittest.mock import MagicMock

# Add backend and workspace root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))
sys.path.append(str(ROOT_DIR))

from friday_core.database import run_db_sync, async_session_maker, Reminder
from friday.chief import Chief


def test_durable_reminders_crud():
    # Setup mock configuration
    cfg = MagicMock()
    cfg._root = str(ROOT_DIR)
    cfg.chief.dir = "../agenda"
    cfg.chief.morning_brief_at = "08:00"
    cfg.chief.night_report_at = "22:00"
    cfg.chief.weekly_review_at = "sun 10:00"
    
    chief = Chief(cfg)

    # Setup clean state
    async def clean_db_start():
        from sqlalchemy import delete
        async with async_session_maker() as session:
            await session.execute(delete(Reminder))
            await session.commit()
    run_db_sync(clean_db_start())
    
    # 1. Add reminder
    msg = chief.add_reminder("call developer", "15:30", "once")
    assert "reminder set" in msg
    
    # 2. List reminders
    lst = chief.list_reminders()
    assert "call developer" in lst
    
    # Verify DB contains the record
    async def get_records():
        from sqlalchemy import select
        async with async_session_maker() as session:
            stmt = select(Reminder).where(Reminder.text == "call developer")
            res = await session.execute(stmt)
            return res.scalars().all()
            
    records = run_db_sync(get_records())
    assert len(records) == 1
    r = records[0]
    assert r.recurrence == "once"
    assert r.timezone == "Asia/Kolkata"
    assert r.fired is False
    
    # 3. Check due reminders (force time advance)
    async def force_due(rid, target):
        from sqlalchemy import update
        async with async_session_maker() as session:
            stmt = update(Reminder).where(Reminder.id == rid).values(target_time=target - _dt.timedelta(minutes=5))
            await session.execute(stmt)
            await session.commit()
            
    run_db_sync(force_due(r.id, _dt.datetime.now()))
    
    due = chief.due_reminders()
    assert len(due) == 1
    assert due[0]["text"] == "call developer"
    
    # 4. Cancel reminder
    # Add a new one to cancel
    chief.add_reminder("buy milk", "+10m", "once")
    assert "buy milk" in chief.list_reminders()
    
    cancel_msg = chief.cancel_reminder("buy milk")
    assert cancel_msg == "cancelled."
    assert "buy milk" not in chief.list_reminders()
    
    # Clean up test records
    async def clean_db():
        from sqlalchemy import delete
        async with async_session_maker() as session:
            await session.execute(delete(Reminder))
            await session.commit()
    run_db_sync(clean_db())


def test_reminder_misfire_policies():
    cfg = MagicMock()
    cfg._root = str(ROOT_DIR)
    cfg.chief.dir = "../agenda"
    cfg.chief.morning_brief_at = "08:00"
    cfg.chief.night_report_at = "22:00"
    cfg.chief.weekly_review_at = "sun 10:00"
    
    chief = Chief(cfg)
    
    async def clean_db_start():
        from sqlalchemy import delete
        async with async_session_maker() as session:
            await session.execute(delete(Reminder))
            from friday_core.database import PendingConfirmation
            await session.execute(delete(PendingConfirmation))
            await session.commit()
    run_db_sync(clean_db_start())

    # 1. Add reminder with skip policy
    chief.add_reminder("skip task", "15:30", "once", misfire_policy="skip")
    
    async def get_reminder_by_text(text: str):
        from sqlalchemy import select
        async with async_session_maker() as session:
            stmt = select(Reminder).where(Reminder.text == text)
            res = await session.execute(stmt)
            return res.scalar_one_or_none()
            
    r_skip = run_db_sync(get_reminder_by_text("skip task"))
    assert r_skip.misfire_policy == "skip"
    
    # Force target time to be 5 minutes ago (misfire!)
    async def force_misfire(rid):
        from sqlalchemy import update
        async with async_session_maker() as session:
            stmt = update(Reminder).where(Reminder.id == rid).values(
                target_time=_dt.datetime.utcnow() - _dt.timedelta(minutes=5)
            )
            await session.execute(stmt)
            await session.commit()
            
    run_db_sync(force_misfire(r_skip.id))
    
    # Check due -> should skip firing
    due_skip = chief.due_reminders()
    assert len(due_skip) == 0
    
    # Verify it is now marked fired in DB
    r_skip_after = run_db_sync(get_reminder_by_text("skip task"))
    assert r_skip_after.fired is True

    # 2. Add reminder with ask policy
    chief.add_reminder("ask task", "15:30", "once", misfire_policy="ask")
    r_ask = run_db_sync(get_reminder_by_text("ask task"))
    assert r_ask.misfire_policy == "ask"
    
    # Force target time to be 5 minutes ago (misfire!)
    run_db_sync(force_misfire(r_ask.id))
    
    # Check due -> should skip firing and create a PendingConfirmation
    due_ask = chief.due_reminders()
    assert len(due_ask) == 0
    
    # Verify PendingConfirmation exists in DB
    async def get_pending_confirmations():
        from friday_core.database import PendingConfirmation
        from sqlalchemy import select
        async with async_session_maker() as session:
            stmt = select(PendingConfirmation).where(PendingConfirmation.tool_name == "fire_reminder")
            res = await session.execute(stmt)
            return res.scalars().all()
            
    confs = run_db_sync(get_pending_confirmations())
    assert len(confs) == 1
    assert confs[0].args["reminder_id"] == str(r_ask.id)
    assert confs[0].args["text"] == "ask task"
    
    # Verify it is marked fired in DB
    r_ask_after = run_db_sync(get_reminder_by_text("ask task"))
    assert r_ask_after.fired is True
    
    # Clean up
    run_db_sync(clean_db_start())


def test_background_job_control_api():
    from apps.api.main import cancel_dashboard_job, pause_dashboard_job, resume_dashboard_job
    from friday_core.database import BackgroundJob
    from unittest.mock import patch, AsyncMock
    import uuid
    
    job_id = uuid.uuid4()
    
    async def setup_job():
        async with async_session_maker() as session:
            job = BackgroundJob(
                id=job_id,
                name="learn_task",
                status="pending",
                payload={"topic": "testing"}
            )
            session.add(job)
            await session.commit()
            
    run_db_sync(setup_job())
    
    # 1. Pause job
    async def run_pause():
        async with async_session_maker() as session:
            return await pause_dashboard_job(job_id, current_device=None, db=session)
            
    res_pause = run_db_sync(run_pause())
    assert res_pause == {"status": "success"}
    
    # Verify paused in DB
    async def get_job():
        from sqlalchemy import select
        async with async_session_maker() as session:
            stmt = select(BackgroundJob).where(BackgroundJob.id == job_id)
            res = await session.execute(stmt)
            return res.scalar_one_or_none()
            
    job = run_db_sync(get_job())
    assert job.status == "paused"
    
    # 2. Resume job (mock redis enqueue)
    mock_pool = MagicMock()
    mock_pool.enqueue_job = AsyncMock()
    mock_pool.aclose = AsyncMock()
    
    async def run_resume():
        async with async_session_maker() as session:
            return await resume_dashboard_job(job_id, current_device=None, db=session)
            
    with patch("friday_core.queue.get_redis_pool", return_value=mock_pool):
        res_resume = run_db_sync(run_resume())
        assert res_resume == {"status": "success"}
        
    job = run_db_sync(get_job())
    assert job.status == "pending"
    
    # 3. Cancel job
    async def run_cancel():
        async with async_session_maker() as session:
            return await cancel_dashboard_job(job_id, current_device=None, db=session)
            
    res_cancel = run_db_sync(run_cancel())
    assert res_cancel == {"status": "success"}
    
    job = run_db_sync(get_job())
    assert job.status == "failed"
    assert job.error == "Cancelled by user request"
    
    # Clean up
    async def clean():
        from sqlalchemy import delete
        async with async_session_maker() as session:
            await session.execute(delete(BackgroundJob).where(BackgroundJob.id == job_id))
            await session.commit()
    run_db_sync(clean())
