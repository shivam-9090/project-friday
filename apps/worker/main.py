import asyncio
import logging
import time
import datetime
import uuid
from arq import cron
from arq.connections import RedisSettings

from friday_core.config import settings
from friday_core.database import async_session_maker, BackgroundJob
from friday_core.event_bus import event_bus

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("friday.worker")

async def update_job_status(job_id: str, status: str, result: str = None, error: str = None):
    """Durable state machine update for background jobs in PostgreSQL."""
    try:
        async with async_session_maker() as session:
            from sqlalchemy import update
            stmt = (
                update(BackgroundJob)
                .where(BackgroundJob.id == uuid.UUID(job_id))
                .values(status=status, result=result, error=error)
            )
            await session.execute(stmt)
            await session.commit()
    except Exception as e:
        logger.error(f"Failed to update job status for {job_id} to {status}: {e}")

async def checkpoint_job(job_id: str, current_step: int, step_artifacts: dict):
    """Checkpoint job progress to database and update last heartbeat time."""
    try:
        async with async_session_maker() as session:
            from sqlalchemy import update
            stmt = (
                update(BackgroundJob)
                .where(BackgroundJob.id == uuid.UUID(job_id))
                .values(
                    current_step=current_step,
                    step_artifacts=step_artifacts,
                    last_heartbeat=datetime.datetime.utcnow(),
                    updated_at=datetime.datetime.utcnow()
                )
            )
            await session.execute(stmt)
            await session.commit()
            logger.info(f"Job {job_id} checkpointed at step {current_step}")
    except Exception as e:
        logger.error(f"Failed to checkpoint job {job_id}: {e}")

async def verify_job_budget_and_deadline(job_id: str) -> bool:
    """Validate if the job is still within its retry budget and deadline constraints."""
    try:
        async with async_session_maker() as session:
            from sqlalchemy import select
            stmt = select(BackgroundJob).where(BackgroundJob.id == uuid.UUID(job_id))
            res = await session.execute(stmt)
            job = res.scalar_one_or_none()
            if not job:
                return True

            now = datetime.datetime.utcnow()
            # Check deadline
            if job.deadline and now > job.deadline:
                logger.error(f"Job {job_id} exceeded deadline: {job.deadline}")
                job.status = "failed"
                job.error = f"Deadline exceeded ({job.deadline})"
                await session.commit()
                return False

            # Check retry budget (max 3 retries)
            if job.retries >= 3:
                logger.error(f"Job {job_id} exceeded retry budget: {job.retries}")
                job.status = "failed"
                job.error = "Retry budget exceeded (max 3 retries)"
                await session.commit()
                return False

            # Update last heartbeat since we are running
            job.last_heartbeat = now
            await session.commit()
    except Exception as e:
        logger.error(f"Error checking budget/deadline for job {job_id}: {e}")
    return True

async def resume_dangling_jobs(ctx):
    """Scan PostgreSQL database on startup and re-enqueue any dangling pending/running jobs."""
    logger.info("Scanning database for dangling background tasks to resume...")
    try:
        from sqlalchemy import select
        async with async_session_maker() as session:
            stmt = select(BackgroundJob).where(BackgroundJob.status.in_(["pending", "running"]))
            res = await session.execute(stmt)
            jobs = res.scalars().all()

            if not jobs:
                logger.info("No dangling jobs to resume.")
                return

            pool = ctx["redis"]
            for job in jobs:
                logger.info(f"Resuming dangling job: {job.name} (job_id: {job.id}, step: {job.current_step})")
                # Increment retry counter on postgres
                job.retries += 1
                job.last_heartbeat = datetime.datetime.utcnow()
                await session.commit()

                # Re-enqueue in redis pool
                if job.name == "learn_task":
                    topic = job.payload.get("topic") if job.payload else "general"
                    await pool.enqueue_job("learn_task", topic=topic, job_id=str(job.id))
                elif job.name == "routine_task":
                    name = job.payload.get("routine") if job.payload else "morning"
                    await pool.enqueue_job("routine_task", name=name, job_id=str(job.id))
            logger.info(f"Successfully re-enqueued {len(jobs)} dangling job(s).")
    except Exception as e:
        logger.error(f"Failed to resume dangling jobs: {e}")

async def learn_task(ctx, topic: str, job_id: str):
    """Executes slow curiosity learning asynchronously in a background thread."""
    logger.info(f"Starting learn task for topic: '{topic}' (job_id: {job_id})")
    await update_job_status(job_id, "running")
    try:
        learner = ctx["learner"]
        loop = asyncio.get_running_loop()
        # Research, synthesize, and write explainer to Obsidian (which triggers watchdog index)
        result = await loop.run_in_executor(None, learner.learn, topic)

        logger.info(f"Learn task completed successfully for: '{topic}'")
        await update_job_status(job_id, "success", result=result)

        # Broadcast success event to EventBus
        async with async_session_maker() as session:
            await event_bus.publish(
                event_type="learned_topic",
                payload={"topic": topic, "result": result, "job_id": job_id},
                db=session
            )
            await session.commit()

        return result
    except Exception as e:
        logger.exception(f"Learn task failed for topic: '{topic}'")
        await update_job_status(job_id, "failed", error=str(e))
        raise e

async def routine_task(ctx, name: str, job_id: str | None = None):
    """Asynchronously composes routine daily briefs, reports, and reviews."""
    logger.info(f"Starting routine composition: '{name}' (job_id: {job_id})")
    if job_id:
        await update_job_status(job_id, "running")
    chief = ctx["chief"]
    loop = asyncio.get_running_loop()

    try:
        if name == "morning":
            brief = await loop.run_in_executor(None, chief.daily_brief)
        elif name == "night":
            brief = await loop.run_in_executor(None, lambda: chief._chat(
                "compose a short night report summarizing tasks done and progress."
            ))
        elif name == "weekly":
            brief = await loop.run_in_executor(None, chief.weekly_review)
        else:
            brief = "unknown routine."

        logger.info(f"Routine '{name}' composed successfully")
        if job_id:
            await update_job_status(job_id, "success", result=brief)

        # Broadcast completed routine to event bus
        async with async_session_maker() as session:
            await event_bus.publish(
                event_type="routine_completed",
                payload={"routine": name, "brief": brief},
                db=session
            )
            await session.commit()

        return brief
    except Exception as e:
        logger.exception(f"Routine task '{name}' failed")
        if job_id:
            await update_job_status(job_id, "failed", error=str(e))
        raise e

async def nightops_tick(ctx):
    """Advance NightOps by one bounded step.

    This is the loop that was missing: without it, starting a night session only
    flipped a status column and nothing ever executed a mission.

    Deliberately one step per invocation — NightOps is a durable state machine
    checkpointed to Postgres between steps, not a single long-running LLM
    conversation that would drift over an 8-hour night.
    """
    runner = ctx.get("nightops_runner")
    if runner is None:
        return
    try:
        async with async_session_maker() as session:
            result = await runner.tick(session)
    except Exception as e:
        logger.error(f"NightOps tick failed: {e}")
        return

    action = result.get("action")
    if action not in ("idle", "session_inactive"):
        logger.info(f"NightOps: {result}")
        try:
            async with async_session_maker() as session:
                await event_bus.publish(
                    event_type="nightops_progress",
                    payload=result,
                    db=session,
                )
                await session.commit()
        except Exception as e:
            logger.warning(f"Failed to publish nightops progress: {e}")


async def memory_reconcile_tick(ctx):
    """Periodically re-check that every vault file is indexed in BOTH
    Postgres and ChromaDB (Memory.reconcile_drift) — re-indexing anything
    drifted and clearing entries for files no longer in the vault.

    This worker has its own Memory instance (on_startup), separate from
    whatever the desktop assistant process is running — assistant.py's own
    scheduler loop does the same check on its side. Both are safe/idempotent
    to run, and this one is the side that still runs in a headless
    deployment with no desktop Baymax process at all.

    Runs every 5 minutes but only actually reconciles once
    cfg.memory.reconcile_interval_hours has elapsed, gated via ctx (mirrors
    cron_scheduler's ctx["fired_routines"] pattern below)."""
    memory = ctx.get("memory")
    cfg = ctx.get("cfg")
    if memory is None or cfg is None:
        return
    interval_s = float(getattr(cfg.memory, "reconcile_interval_hours", 6)) * 3600
    if interval_s <= 0:
        return
    last = ctx.get("_last_memory_reconcile")
    now = time.monotonic()
    if last is not None and (now - last) < interval_s:
        return
    ctx["_last_memory_reconcile"] = now
    try:
        report = memory.reconcile_drift()
        if report["drifted"] or report["orphaned"]:
            logger.info(f"Memory reconcile: reindexed={report['reindexed']} "
                        f"orphans_cleared={report['orphans_cleared']}")
    except Exception as e:
        logger.error(f"Memory reconcile tick failed: {e}")


async def cron_scheduler(ctx):
    """arq cron task running every minute to process reminders, focus timer, and routines."""
    try:
        await ctx["redis"].set("friday:worker_heartbeat", "active", ex=90)
    except Exception as e:
        logger.warning(f"Failed to write worker heartbeat to Redis: {e}")
    chief = ctx["chief"]
    loop = asyncio.get_running_loop()

    # 1. Process due reminders
    try:
        fired_reminders = await loop.run_in_executor(None, chief.due_reminders)
        if fired_reminders:
            logger.info(f"Scheduler triggered {len(fired_reminders)} reminders")
            async with async_session_maker() as session:
                for r in fired_reminders:
                    await event_bus.publish(
                        event_type="reminder_fired",
                        payload={"text": r["text"], "id": r["id"]},
                        db=session
                    )
                await session.commit()
    except Exception as e:
        logger.error(f"Scheduler failed checking reminders: {e}")

    # 2. Process focus timer elapsed
    try:
        focus_done = await loop.run_in_executor(None, chief.focus_elapsed)
        if focus_done:
            logger.info("Scheduler triggered focus session elapsed")
            async with async_session_maker() as session:
                await event_bus.publish(
                    event_type="focus_elapsed",
                    payload=focus_done,
                    db=session
                )
                await session.commit()
    except Exception as e:
        logger.error(f"Scheduler failed checking focus session: {e}")

    # 3. Check for routines (morning brief, night report, weekly review)
    try:
        now_time = time.localtime()
        day = time.strftime("%Y-%m-%d", now_time)
        hm = time.strftime("%H:%M", now_time)
        dow_hm = time.strftime("%a %H:%M", now_time).lower()

        c = ctx["cfg"].chief
        plan = [("morning", getattr(c, "morning_brief_at", "")),
                ("night", getattr(c, "night_report_at", ""))]

        if "fired_routines" not in ctx:
            ctx["fired_routines"] = set()

        for name, at in plan:
            if at and hm == at and (day, name) not in ctx["fired_routines"]:
                ctx["fired_routines"].add((day, name))
                logger.info(f"Triggering scheduled routine: {name}")
                from friday_core.queue import enqueue_routine_job
                await enqueue_routine_job(name)

        wk = getattr(c, "weekly_review_at", "")
        if wk and dow_hm == wk.lower() and (day, "weekly") not in ctx["fired_routines"]:
            ctx["fired_routines"].add((day, "weekly"))
            logger.info("Triggering scheduled weekly review routine")
            from friday_core.queue import enqueue_routine_job
            await enqueue_routine_job("weekly")
    except Exception as e:
        logger.error(f"Scheduler failed checking routines: {e}")

async def on_startup(ctx):
    from friday.config import load as load_config
    from friday.chief import Chief
    from friday.learner import Learner
    from friday.memory import Memory
    from arq import create_pool

    cfg = load_config()
    memory = Memory(cfg)
    chief = Chief(cfg)
    learner = Learner(cfg, memory=memory)

    ctx["cfg"] = cfg
    ctx["memory"] = memory
    ctx["chief"] = chief
    ctx["learner"] = learner
    ctx["redis"] = await create_pool(RedisSettings(host=settings.redis.host, port=settings.redis.port))

    # NightOps: planner/executor/critic + a tool dispatcher that goes through the
    # kernel, so autonomous overnight work is subject to exactly the same policy
    # engine and audit trail as anything the user asks for out loud.
    try:
        from friday.night_agent import NightAgent
        from friday.tools import ToolRegistry
        from friday_core.kernel.nightops_runner import NightOpsRunner
        from friday_core.kernel.runtime import ExecutionKernel
        from friday_core.kernel.models import TurnContext

        night_tools = ToolRegistry(cfg, memory=memory, chief=chief, learner=learner)
        night_kernel = ExecutionKernel(tools=night_tools, cfg=cfg)

        def _night_dispatch(tool_name: str, args: dict) -> str:
            return night_kernel.execute_tool_sync(
                tool=tool_name,
                arguments=args,
                context=TurnContext(source="pc", user_text=f"[nightops] {tool_name}"),
            )

        ctx["nightops_runner"] = NightOpsRunner(
            agent=NightAgent(host=cfg.llm.host, model=cfg.llm.model),
            execute_tool=_night_dispatch,
        )
        logger.info("NightOps runner ready.")
    except Exception as e:
        logger.error(f"NightOps runner unavailable: {e}")
        ctx["nightops_runner"] = None
    # Resume any dangling running/pending tasks from PostgreSQL
    asyncio.create_task(resume_dangling_jobs(ctx))
    logger.info("Background Worker startup complete.")

async def on_shutdown(ctx):
    if "redis" in ctx:
        await ctx["redis"].close()
    if "memory" in ctx and hasattr(ctx["memory"], "_observer"):
        try:
            ctx["memory"]._observer.stop()
            ctx["memory"]._observer.join()
        except Exception:
            pass
    logger.info("Background Worker shutdown complete.")

class WorkerSettings:
    functions = [learn_task, routine_task, nightops_tick, memory_reconcile_tick]
    cron_jobs = [
        cron(cron_scheduler, second=0),
        # One NightOps step every 30s. Steps checkpoint to Postgres, so this
        # paces autonomous work without ever holding a long-lived LLM context.
        cron(nightops_tick, second={0, 30}),
        # Checks every 5 minutes; actually reconciles only every
        # reconcile_interval_hours (gated internally via ctx).
        cron(memory_reconcile_tick, minute=set(range(0, 60, 5))),
    ]
    redis_settings = RedisSettings(host=settings.redis.host, port=settings.redis.port)
    on_startup = on_startup
    on_shutdown = on_shutdown
