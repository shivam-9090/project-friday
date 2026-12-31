"""friday_core/kernel/adapters/background_jobs.py

BackgroundJobAdapter — routes slow tools to the arq worker.

Tools classified as BACKGROUND_TOOLS (research, learning, indexing) should
not block the interactive LLM reply. This adapter enqueues them as arq jobs
instead of executing inline.

The response from enqueuing is a human-friendly status string like:
    "Started background task: research_topic (job: abc123)"
"""
from __future__ import annotations

import uuid
from typing import Any


class BackgroundJobAdapter:
    """Routes slow tool calls to the arq background worker.

    Usage:
        adapter = BackgroundJobAdapter(arq_redis_pool)
        result = adapter.enqueue("research_topic", {"query": "TensorRT-LLM"})
    """

    def __init__(self, redis_pool: Any = None):
        """
        Args:
            redis_pool: arq Redis pool (ArqRedis). If None, falls back to
                        a direct function call (useful in tests).
        """
        self._pool = redis_pool

    def enqueue(self, tool_name: str, arguments: dict) -> str:
        """Enqueue a background tool call.

        Returns a short status string suitable for returning to the Brain.
        """
        job_id = uuid.uuid4().hex[:10]
        if self._pool is None:
            return f"[background] Would enqueue '{tool_name}' (job: {job_id}) — no Redis pool connected."

        # Import arq here to avoid circular imports at module load time
        from friday_core.database import run_db_sync

        async def _enqueue():
            await self._pool.enqueue_job(
                "run_background_tool",
                job_id,
                tool_name,
                arguments,
                _job_id=job_id,
            )

        run_db_sync(_enqueue())
        return f"Started background task: {tool_name} (job: {job_id})"
