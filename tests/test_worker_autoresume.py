from __future__ import annotations

import sys
import uuid
import datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

# Add backend and workspace root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))
sys.path.append(str(ROOT_DIR))

import pytest
from friday_core.database import run_db_sync, async_session_maker, BackgroundJob
from apps.worker.main import verify_job_budget_and_deadline, resume_dangling_jobs


@pytest.fixture(autouse=True)
def clean_background_jobs():
    async def run_clean():
        from sqlalchemy import delete
        async with async_session_maker() as session:
            await session.execute(delete(BackgroundJob))
            await session.commit()
    run_db_sync(run_clean())
    yield
    run_db_sync(run_clean())


def test_job_budget_and_deadline_enforcement():
    job_id_retry = uuid.uuid4()
    job_id_deadline = uuid.uuid4()
    job_id_ok = uuid.uuid4()

    now = datetime.datetime.utcnow()

    async def setup_jobs():
        async with async_session_maker() as session:
            # Job 1: Exceeded retries limit (3)
            job1 = BackgroundJob(
                id=job_id_retry,
                name="learn_task",
                status="pending",
                retries=3
            )
            # Job 2: Exceeded deadline
            job2 = BackgroundJob(
                id=job_id_deadline,
                name="learn_task",
                status="pending",
                deadline=now - datetime.timedelta(minutes=5)
            )
            # Job 3: OK job
            job3 = BackgroundJob(
                id=job_id_ok,
                name="learn_task",
                status="pending",
                deadline=now + datetime.timedelta(hours=2)
            )
            session.add_all([job1, job2, job3])
            await session.commit()

    run_db_sync(setup_jobs())

    # Verify Job 1 fails budget check
    async def check_job1():
        return await verify_job_budget_and_deadline(str(job_id_retry))
    ok1 = run_db_sync(check_job1())
    assert ok1 is False

    # Verify Job 2 fails budget check
    async def check_job2():
        return await verify_job_budget_and_deadline(str(job_id_deadline))
    ok2 = run_db_sync(check_job2())
    assert ok2 is False

    # Verify Job 3 passes budget check
    async def check_job3():
        return await verify_job_budget_and_deadline(str(job_id_ok))
    ok3 = run_db_sync(check_job3())
    assert ok3 is True

    # Check updated statuses in DB
    async def verify_db():
        async with async_session_maker() as session:
            j1 = await session.get(BackgroundJob, job_id_retry)
            j2 = await session.get(BackgroundJob, job_id_deadline)
            j3 = await session.get(BackgroundJob, job_id_ok)
            return j1.status, j1.error, j2.status, j2.error, j3.status

    j1_status, j1_err, j2_status, j2_err, j3_status = run_db_sync(verify_db())
    assert j1_status == "failed"
    assert "Retry budget exceeded" in j1_err
    assert j2_status == "failed"
    assert "Deadline exceeded" in j2_err
    assert j3_status == "pending"


def test_resume_dangling_jobs_on_startup():
    job_id_dangling1 = uuid.uuid4()
    job_id_dangling2 = uuid.uuid4()

    async def setup_dangling():
        async with async_session_maker() as session:
            # Dangling job 1: pending
            job1 = BackgroundJob(
                id=job_id_dangling1,
                name="learn_task",
                status="pending",
                payload={"topic": "dangling_topic"}
            )
            # Dangling job 2: running
            job2 = BackgroundJob(
                id=job_id_dangling2,
                name="routine_task",
                status="running",
                payload={"routine": "morning"}
            )
            session.add_all([job1, job2])
            await session.commit()

    run_db_sync(setup_dangling())

    # Mock Redis pool
    mock_redis = MagicMock()
    # We mock enqueue_job to run synchronously via standard mock calls
    mock_redis.enqueue_job = MagicMock()

    async def run_resume():
        # arq create_pool returns an async mock, so we adapt enqueue_job
        async_mock_redis = AsyncMock()
        async_mock_redis.enqueue_job = AsyncMock()

        ctx = {"redis": async_mock_redis}
        await resume_dangling_jobs(ctx)

        # return call args to assert in sync test context
        return async_mock_redis.enqueue_job.call_args_list

    enqueue_calls = run_db_sync(run_resume())

    # Verify both jobs were submitted back to arq pool
    assert len(enqueue_calls) == 2
    call_names = [c.args[0] for c in enqueue_calls]
    assert "learn_task" in call_names
    assert "routine_task" in call_names

    # Verify retry counters were incremented in DB
    async def verify_retries():
        async with async_session_maker() as session:
            j1 = await session.get(BackgroundJob, job_id_dangling1)
            j2 = await session.get(BackgroundJob, job_id_dangling2)
            return j1.retries, j2.retries

    j1_retries, j2_retries = run_db_sync(verify_retries())
    assert j1_retries == 1
    assert j2_retries == 1
