import uuid
from arq import create_pool
from arq.connections import RedisSettings
from friday_core.config import settings
from friday_core.database import async_session_maker, BackgroundJob

async def get_redis_pool():
    return await create_pool(RedisSettings(host=settings.redis.host, port=settings.redis.port))

async def enqueue_learn_job(topic: str) -> str:
    """Creates a background job record in PostgreSQL and enqueues to arq."""
    job_id = uuid.uuid4()
    
    async with async_session_maker() as session:
        job = BackgroundJob(
            id=job_id,
            name="learn_task",
            status="pending",
            payload={"topic": topic}
        )
        session.add(job)
        await session.commit()

    pool = await get_redis_pool()
    try:
        await pool.enqueue_job("learn_task", topic=topic, job_id=str(job_id))
    finally:
        await pool.aclose()
    return str(job_id)

async def enqueue_routine_job(name: str) -> str:
    """Creates a routine job record in PostgreSQL and enqueues to arq."""
    job_id = uuid.uuid4()
    
    async with async_session_maker() as session:
        job = BackgroundJob(
            id=job_id,
            name="routine_task",
            status="pending",
            payload={"routine": name}
        )
        session.add(job)
        await session.commit()

    pool = await get_redis_pool()
    try:
        await pool.enqueue_job("routine_task", name=name, job_id=str(job_id))
    finally:
        await pool.aclose()
    return str(job_id)
