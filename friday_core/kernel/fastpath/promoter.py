"""friday_core/kernel/fastpath/promoter.py

FastPath Promoter — promotes repeated successful LLM tool traces to FBC programs.

Analyzes execution history in the database. If a user command pattern produces
the same sequence of successful tool calls at least N times, it compiles the
workflow into a signed .fbc program and registers it as a FastPath pattern.
"""
from __future__ import annotations

import logging

from friday_core.kernel.fvpu.fbc_compiler import FBCCompiler
from friday_core.kernel.fastpath.cache import FastPathCache
from friday_core.kernel.fastpath.matcher import FastPathMatcher
from friday_core.kernel.models import (
    CompilationSnapshot,
    ExecutionPlan,
    ExecutionRetryPolicy,
    ExecutionStep,
)

logger = logging.getLogger("friday.fastpath.promoter")


class FastPathPromoter:
    """Monitors successful execution traces and promotes them to FastPath workflows."""

    def __init__(
        self,
        cache: FastPathCache,
        matcher: FastPathMatcher,
        compiler: FBCCompiler,
        min_successes: int = 3,
    ) -> None:
        self.cache = cache
        self.matcher = matcher
        self.compiler = compiler
        self.min_successes = min_successes

    def record_and_evaluate(self, user_text: str, current_run_id: str) -> str | None:
        """Evaluate if the current successful run qualifies for promotion.

        Args:
            user_text: The user's input query.
            current_run_id: The UUID of the current ExecutionRun.

        Returns:
            The name of the promoted workflow if promoted, else None.
        """
        if not user_text:
            return None

        # Check if already matched by FastPath to avoid redundant compilation
        matched = self.matcher.match(user_text)
        if matched:
            return None

        try:
            from friday_core.database import run_db_sync
            return run_db_sync(self._evaluate_async(user_text, current_run_id))
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[fastpath] Promotion evaluation failed: {e}")
            return None

    async def _evaluate_async(self, user_text: str, current_run_id: str) -> str | None:
        import uuid
        from sqlalchemy import select
        from friday_core.database import async_session_maker, ExecutionRun, ExecutionStepRecord

        try:
            cur_run_uuid = uuid.UUID(current_run_id)
        except ValueError:
            return None

        async with async_session_maker() as session:
            # 1. Fetch current run and its steps
            stmt = select(ExecutionRun).where(ExecutionRun.id == cur_run_uuid)
            res = await session.execute(stmt)
            cur_run = res.scalar_one_or_none()
            if not cur_run or cur_run.state != "completed":
                return None

            # Get steps ordered by completion
            step_stmt = (
                select(ExecutionStepRecord)
                .where(ExecutionStepRecord.run_id == cur_run_uuid)
                .order_by(ExecutionStepRecord.completed_at)
            )
            step_res = await session.execute(step_stmt)
            cur_steps = self._collapse_retry_attempts(step_res.scalars().all())
            if not cur_steps:
                return None

            # R3 tools are blocked from auto-compilation
            if any(s.risk_level == "R3" for s in cur_steps):
                logger.debug("[fastpath] Run contains R3 tools; skipping promotion.")
                return None

            # 2. Query similar completed runs with same user_text
            normalized_text = self.matcher.normalize(user_text)
            similar_stmt = (
                select(ExecutionRun)
                .where(ExecutionRun.user_text == user_text)
                .where(ExecutionRun.state == "completed")
                .order_by(ExecutionRun.started_at.desc())
                .limit(10)
            )
            sim_res = await session.execute(similar_stmt)
            similar_runs = sim_res.scalars().all()

            if len(similar_runs) < self.min_successes:
                return None

            # Verify if past runs produced the exact same sequence of tool names
            matching_run_ids = []
            cur_tool_seq = [s.tool_name for s in cur_steps]

            for run in similar_runs:
                run_steps_stmt = (
                    select(ExecutionStepRecord)
                    .where(ExecutionStepRecord.run_id == run.id)
                    .order_by(ExecutionStepRecord.completed_at)
                )
                run_steps_res = await session.execute(run_steps_stmt)
                run_steps = self._collapse_retry_attempts(run_steps_res.scalars().all())
                tool_seq = [s.tool_name for s in run_steps]
                if tool_seq == cur_tool_seq:
                    matching_run_ids.append(run.id)

            if len(matching_run_ids) < self.min_successes:
                return None

            # 3. Promote! Compile FBC program
            # Build an ExecutionPlan from the current steps to pass to the compiler
            compiled_evidence = cur_run.compiled_plan
            evidence_steps = {}
            if isinstance(compiled_evidence, dict):
                evidence_steps = {
                    step.get("id"): step
                    for step in compiled_evidence.get("steps", [])
                    if isinstance(step, dict) and step.get("id")
                }
            steps_models = []
            for s in cur_steps:
                prior = evidence_steps.get(s.step_id, {})
                retry_policy = prior.get("retry_policy") or {
                    "max_attempts": 2 if s.risk_level == "R0" else 1,
                }
                steps_models.append(ExecutionStep(
                    id=s.step_id,
                    tool=s.tool_name,
                    arguments=s.arguments or {},
                    risk=s.risk_level,  # type: ignore
                    timeout_seconds=s.timeout_seconds,
                    idempotency_key=s.idempotency_key,
                    retry_policy=ExecutionRetryPolicy.model_validate(retry_policy),
                    retry_safe=bool(prior.get("retry_safe", s.risk_level == "R0")),
                    device=s.device or "any",
                    run_in_background=s.run_in_background,
                ))

            # Make a sanitised workflow name
            sanitized_name = "wf_" + "".join(c if c.isalnum() else "_" for c in normalized_text)
            sanitized_name = sanitized_name.strip("_")[:40]

            compile_snapshot = None
            if isinstance(compiled_evidence, dict):
                raw_snapshot = compiled_evidence.get("compile_snapshot")
                if raw_snapshot:
                    try:
                        compile_snapshot = CompilationSnapshot.model_validate(raw_snapshot)
                    except ValueError:
                        logger.warning(
                            "[fastpath] Ignoring invalid compile snapshot on run %s",
                            current_run_id,
                        )

            plan = ExecutionPlan(
                source=cur_run.source,  # type: ignore
                response_mode=cur_run.response_mode,  # type: ignore
                steps=steps_models,
                user_text=user_text,
                compile_snapshot=compile_snapshot,
            )

            program = self.compiler.compile(plan, name=sanitized_name)
            self.cache.set(sanitized_name, program)
            self.matcher.register_pattern(user_text, sanitized_name)
            
            logger.info(f"[fastpath] Promoted workflow '{sanitized_name}' for query '{user_text}'")
            return sanitized_name

    @staticmethod
    def _collapse_retry_attempts(records: list) -> list:
        """Represent multiple attempt rows as one logical plan step."""
        order: list[str] = []
        latest = {}
        for record in records:
            if record.step_id not in latest:
                order.append(record.step_id)
            previous = latest.get(record.step_id)
            if previous is None or (record.retries or 0) >= (previous.retries or 0):
                latest[record.step_id] = record
        return [latest[step_id] for step_id in order]
