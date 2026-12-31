"""friday_core/kernel/nightops_runner.py

The NightOps mission execution loop.

Everything around this already existed — the schema, the lease coordinator, the
planner/executor agent, the safety policy, the REST endpoints — but nothing ever
drove it. `POST /night/sessions/{id}/start` flipped a status column and no
process ever picked the mission up. This module is that process.

Design constraints, from new/night.ops.md:

  * NOT one long LLM conversation. Each tick plans and runs exactly ONE bounded
    step, then checkpoints to Postgres. Context corruption over 8 hours is the
    failure mode this avoids.
  * Nothing advances on the model's say-so. Every step is judged by an
    independent critic against the tool's real output.
  * Every mutation passes the deterministic NightOpsPolicy first — capability
    allow-list and workspace path containment — never the LLM's judgement.
  * Crash-safe. Work is leased with an expiring heartbeat; a killed worker's
    missions are reclaimed rather than lost or double-run.

One tick = at most one step of one mission. Call it on a schedule.
"""
from __future__ import annotations

import datetime
import logging
import uuid
from typing import Any, Callable, Optional

from sqlalchemy import select
from sqlalchemy.orm import selectinload

from friday_core.database import (
    Mission,
    MissionStep,
    NightSession,
    NotificationOutbox,
    StepAttempt,
)
from friday_core.kernel.nightops import NightOpsCoordinator
from friday_core.security import NightOpsPolicy

logger = logging.getLogger("friday.nightops")

# A mission that has burned this many attempts on one step is not going to get
# there by trying again — stop and leave a blocker for the morning.
DEFAULT_MAX_ATTEMPTS = 4

# Lease length. Must comfortably exceed one step's wall time, or a slow-but-alive
# step gets reclaimed out from under itself.
LEASE_SECONDS = 600


class NightOpsRunner:
    """Drives NightOps missions one bounded step at a time."""

    def __init__(
        self,
        agent: Any = None,                       # NightAgent
        execute_tool: Optional[Callable[[str, dict], str]] = None,
        coordinator: Optional[NightOpsCoordinator] = None,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    ):
        """
        Args:
            agent: NightAgent (planner / executor / critic / reporter).
            execute_tool: Callable (tool_name, args) -> result string. Injected
                so the loop is testable without a live tool registry, and so the
                caller decides whether execution goes through the kernel.
            coordinator: NightOpsCoordinator for lease management.
            max_attempts: Attempts allowed on a single step before it blocks.
        """
        self._agent = agent
        self._execute_tool = execute_tool
        self._coordinator = coordinator or NightOpsCoordinator()
        self._max_attempts = max_attempts

    # ── Policy ─────────────────────────────────────────────────────────────

    @staticmethod
    def build_policy(session: NightSession) -> NightOpsPolicy:
        """Turn a session's stored contract into an enforceable policy object."""
        contract = session.capabilities_contract or {}
        return NightOpsPolicy(
            allowed_workspaces=list(session.allowed_workspaces or []),
            allowed_caps=list(contract.get("allow", [])),
            forbidden_caps=list(contract.get("deny", [])),
        )

    # ── Session lifecycle ──────────────────────────────────────────────────

    async def enforce_deadlines(self, db) -> int:
        """Stop any running session past its deadline. Returns how many stopped."""
        now = datetime.datetime.utcnow()
        stmt = (
            select(NightSession)
            .where(NightSession.status == "running")
            .options(selectinload(NightSession.missions))
        )
        res = await db.execute(stmt)
        stopped = 0
        for ns in res.scalars().all():
            if ns.deadline and now >= ns.deadline:
                ns.status = "completed"
                for m in ns.missions:
                    if m.status in ("ready", "running", "verifying"):
                        m.status = "blocked"
                        m.lease_owner = None
                        m.lease_expires_at = None
                db.add(NotificationOutbox(
                    title=f"NightOps session '{ns.name}' reached its deadline",
                    body=(f"Deadline {ns.deadline} passed. Unfinished missions were "
                          f"marked blocked and left for review."),
                    status="pending",
                ))
                stopped += 1
                logger.info(f"[nightops] session '{ns.name}' stopped at deadline")
        if stopped:
            await db.commit()
        return stopped

    async def _active_session_for(self, db, mission: Mission) -> Optional[NightSession]:
        """The mission's session, but only if it is still running."""
        ns = await db.get(NightSession, mission.session_id)
        if ns is None or ns.status != "running":
            return None
        return ns

    # ── One tick ───────────────────────────────────────────────────────────

    async def tick(self, db) -> dict:
        """Advance NightOps by at most one step.

        Returns a small dict describing what happened, for logging and tests.
        """
        # 1. Recover anything a dead worker was holding.
        reclaimed = await self._coordinator.reclaim_expired_leases(
            db, max_attempts_per_step=self._max_attempts
        )

        # 2. Retire sessions that ran out of night.
        await self.enforce_deadlines(db)

        # 3. Claim a mission.
        mission = await self._coordinator.acquire_mission_lease(
            db, lease_duration_seconds=LEASE_SECONDS
        )
        if mission is None:
            await db.commit()
            return {"action": "idle", "reclaimed": reclaimed}

        session = await self._active_session_for(db, mission)
        if session is None:
            # Session was paused or cancelled under us — put the mission back.
            await self._coordinator.release_mission_lease(db, mission.id, "ready")
            await db.commit()
            return {"action": "session_inactive", "mission_id": str(mission.id)}

        policy = self.build_policy(session)

        try:
            result = await self._advance_mission(db, session, mission, policy)
        except Exception as e:  # noqa: BLE001 — a bad mission must not kill the loop
            logger.exception(f"[nightops] mission '{mission.title}' raised")
            await self._fail_mission(db, mission, f"runner error: {e}")
            await db.commit()
            return {"action": "error", "mission_id": str(mission.id), "error": str(e)}

        await db.commit()
        result["reclaimed"] = reclaimed
        return result

    async def _advance_mission(self, db, session, mission, policy) -> dict:
        # Plan on first contact.
        steps = await self._load_steps(db, mission.id)
        if not steps:
            planned = await self._agent.plan_mission(db, mission, policy)
            if not planned:
                await self._fail_mission(db, mission, "planner produced no usable plan")
                return {"action": "plan_failed", "mission_id": str(mission.id)}
            steps = await self._load_steps(db, mission.id)
            logger.info(f"[nightops] planned {len(steps)} steps for '{mission.title}'")
            await self._coordinator.heartbeat_mission(db, mission.id, LEASE_SECONDS)
            return {"action": "planned", "mission_id": str(mission.id), "steps": len(steps)}

        step = next((s for s in steps if s.status == "pending"), None)
        if step is None:
            return await self._complete_mission(db, mission, steps)

        return await self._run_step(db, mission, step, policy)

    async def _run_step(self, db, mission, step, policy) -> dict:
        attempt_number = len(step.attempts) + 1
        attempt = StepAttempt(
            step_id=step.id,
            attempt_number=attempt_number,
            started_at=datetime.datetime.utcnow(),
        )
        db.add(attempt)

        step.status = "running"
        await db.flush()

        # a. Executor picks the tool. This is where NightOpsPolicy runs — the
        #    capability allow-list and workspace containment, in plain Python.
        try:
            ok, detail = await self._agent.execute_step(db, mission, step, policy)
        except Exception as e:  # noqa: BLE001 — an LLM/agent hiccup is exactly as
            # retryable as a tool_error below; letting it escape to tick()'s
            # catch-all used to fail the WHOLE MISSION on the first occurrence,
            # skipping the entire retry budget that tool_error already gets.
            return await self._record_failure(db, mission, step, attempt,
                                              f"agent raised: {e}",
                                              classification="agent_error")
        if not ok:
            return await self._record_failure(db, mission, step, attempt, detail,
                                              classification="policy_or_parse")

        # b. Run it for real.
        try:
            output = self._dispatch(step.tool_name, step.tool_args or {})
        except Exception as e:  # noqa: BLE001
            return await self._record_failure(db, mission, step, attempt,
                                              f"tool raised: {e}",
                                              classification="tool_error")

        attempt.raw_output = (output or "")[:20000]

        # c. Independent verification. "The model said it worked" is not evidence.
        passed, reason = self._agent.verify_step(mission, step, output)
        if not passed:
            return await self._record_failure(db, mission, step, attempt,
                                              f"verification failed: {reason}",
                                              classification="verification_failed")

        # d. Checkpoint success.
        attempt.completed_at = datetime.datetime.utcnow()
        attempt.classification = "success"
        step.status = "completed"
        step.completed_at = datetime.datetime.utcnow()
        step.evidence = {
            "tool": step.tool_name,
            "verified": True,
            "reason": reason,
            "output_excerpt": (output or "")[:500],
        }
        mission.current_attempt = 0
        await self._coordinator.heartbeat_mission(db, mission.id, LEASE_SECONDS)
        await db.flush()

        logger.info(f"[nightops] step {step.step_number} of '{mission.title}' verified")
        return {
            "action": "step_completed",
            "mission_id": str(mission.id),
            "step_number": step.step_number,
        }

    async def _record_failure(self, db, mission, step, attempt, detail,
                              classification: str) -> dict:
        attempt.completed_at = datetime.datetime.utcnow()
        attempt.error_message = detail
        attempt.classification = classification

        mission.current_attempt += 1
        if mission.current_attempt >= self._max_attempts:
            step.status = "failed"
            await self._block_mission(
                db, mission,
                f"step {step.step_number} failed {mission.current_attempt}x: {detail}",
            )
            logger.warning(f"[nightops] '{mission.title}' blocked: {detail}")
            return {
                "action": "mission_blocked",
                "mission_id": str(mission.id),
                "step_number": step.step_number,
                "detail": detail,
            }

        # Leave the step pending so the next tick replans it with the failure
        # visible in the timeline.
        step.status = "pending"
        await self._coordinator.heartbeat_mission(db, mission.id, LEASE_SECONDS)
        await db.flush()
        logger.info(f"[nightops] step {step.step_number} retry "
                    f"{mission.current_attempt}/{self._max_attempts}: {detail}")
        return {
            "action": "step_retry",
            "mission_id": str(mission.id),
            "step_number": step.step_number,
            "attempt": mission.current_attempt,
            "detail": detail,
        }

    async def _complete_mission(self, db, mission, steps) -> dict:
        summary = self._agent.summarize_mission(mission, steps)
        db.add(NotificationOutbox(
            title=f"NightOps mission complete: {mission.title}",
            body=summary,
            status="pending",
        ))
        await self._coordinator.release_mission_lease(db, mission.id, "completed")
        await db.flush()
        logger.info(f"[nightops] mission '{mission.title}' completed")
        return {"action": "mission_completed", "mission_id": str(mission.id)}

    async def _block_mission(self, db, mission, reason: str) -> None:
        db.add(NotificationOutbox(
            title=f"NightOps mission blocked: {mission.title}",
            body=f"{reason}\n\nLeft for review — no further attempts will be made.",
            status="pending",
        ))
        await self._coordinator.release_mission_lease(db, mission.id, "blocked")
        await db.flush()

    async def _fail_mission(self, db, mission, reason: str) -> None:
        db.add(NotificationOutbox(
            title=f"NightOps mission failed: {mission.title}",
            body=reason,
            status="pending",
        ))
        await self._coordinator.release_mission_lease(db, mission.id, "failed")
        await db.flush()

    # ── Helpers ────────────────────────────────────────────────────────────

    def _dispatch(self, tool_name: str, args: dict) -> str:
        if self._execute_tool is None:
            raise RuntimeError(
                "NightOpsRunner has no tool dispatcher — pass execute_tool=..."
            )
        return str(self._execute_tool(tool_name, args))

    @staticmethod
    async def _load_steps(db, mission_id: uuid.UUID) -> list[MissionStep]:
        stmt = (
            select(MissionStep)
            .where(MissionStep.mission_id == mission_id)
            .order_by(MissionStep.step_number.asc())
            .options(selectinload(MissionStep.attempts))
        )
        res = await db.execute(stmt)
        return list(res.scalars().all())
