"""friday_core/kernel/scheduler.py

Priority scheduler for the Friday Cognitive Runtime.

Implements three priority levels:
    P0 — realtime: STT, TTS, barge-in detection (never queued)
    P1 — interactive: main LLM turn + inline tool calls (low latency)
    P2 — background: vision analysis, learning, curiosity jobs → arq

Rules (from kernel.build.md §Resource Scheduler):
- STT and TTS never wait behind background learning
- Only one history-mutating operation per conversation_id at a time
- Different conversations can run safe read-only tools concurrently
- P2 work queued during P0 activity is deferred until P0/P1 drain

The Scheduler is a lightweight asyncio-aware class. For background (P2)
tools it delegates to the BackgroundJobAdapter (arq) instead of running
inline.
"""
from __future__ import annotations

import asyncio
import threading
from collections import defaultdict
from typing import Callable


class Priority:
    REALTIME = 0    # STT, TTS, barge-in — never queued, always immediate
    INTERACTIVE = 1 # LLM turn + inline tools
    BACKGROUND = 2  # vision, learning, indexing → arq


# ── Conversation Lock ─────────────────────────────────────────────────────────

class ConversationLockManager:
    """One asyncio.Lock per conversation_id.

    Prevents concurrent history mutations (two turns racing to append
    messages to the same conversation).

    Read-only tools (R0) are allowed to run without the lock.
    """

    def __init__(self):
        self._locks: dict[str, asyncio.Lock] = {}
        self._meta_lock = threading.Lock()

    def get_lock(self, conversation_id: str) -> asyncio.Lock:
        with self._meta_lock:
            if conversation_id not in self._locks:
                self._locks[conversation_id] = asyncio.Lock()
            return self._locks[conversation_id]

    def release_all(self, conversation_id: str) -> None:
        with self._meta_lock:
            self._locks.pop(conversation_id, None)


# ── Priority Scheduler ────────────────────────────────────────────────────────

class PriorityScheduler:
    """Routes tool executions to the correct priority tier.

    Usage (from Runtime):
        scheduler = PriorityScheduler(background_adapter)
        result = scheduler.route(step, executor_fn)
    """

    def __init__(self, background_adapter=None):
        """
        Args:
            background_adapter: BackgroundJobAdapter instance (or None in tests).
        """
        self._bg = background_adapter
        self._lock_manager = ConversationLockManager()
        # Lightweight per-priority depth counters (for ResourceSample reporting)
        self._depth: dict[int, int] = defaultdict(int)

    # ── Public API ────────────────────────────────────────────────────────

    def route(
        self,
        step,               # ExecutionStep
        executor_fn: Callable[[], str],
        conversation_id: str | None = None,
    ) -> str:
        """Route a step to the correct execution tier and run it.

        Args:
            step: Compiled ExecutionStep.
            executor_fn: Zero-argument callable that executes the step inline.
            conversation_id: For conversation lock management.

        Returns:
            Result string (or a background job status string for P2).
        """
        priority = self._classify(step)

        if priority == Priority.REALTIME:
            # P0: run immediately, no queuing, no locking
            return self._run_inline(executor_fn, priority)

        if priority == Priority.BACKGROUND or step.run_in_background:
            # P2: route to arq background worker
            return self._route_background(step)

        # P1: interactive — run inline, acquire conversation lock for mutations
        is_mutation = step.risk != "R0"
        if is_mutation and conversation_id:
            return self._run_with_lock(executor_fn, priority, conversation_id)

        return self._run_inline(executor_fn, priority)

    # ── Classification ────────────────────────────────────────────────────

    @staticmethod
    def _classify(step) -> int:
        """Classify a step into P0/P1/P2 based on tool name and flags."""
        realtime_tools = frozenset({
            "stt_stream", "tts_speak", "tts_cancel", "vad_listen",
            "barge_in_detect",
        })
        if step.tool in realtime_tools:
            return Priority.REALTIME
        if step.run_in_background:
            return Priority.BACKGROUND
        return Priority.INTERACTIVE

    # ── Execution ─────────────────────────────────────────────────────────

    def _run_inline(self, fn: Callable, priority: int) -> str:
        self._depth[priority] += 1
        try:
            return fn()
        finally:
            self._depth[priority] -= 1

    def _run_with_lock(self, fn: Callable, priority: int, conversation_id: str) -> str:
        """Run fn while holding the per-conversation mutation lock.

        This is a synchronous wrapper — it runs the lock acquisition on the
        shared db async loop thread so that the Brain's sync context is not
        blocked by a new event loop.
        """
        from friday_core.database import run_db_sync

        lock = self._lock_manager.get_lock(conversation_id)

        async def _locked():
            async with lock:
                # Run the synchronous tool function in a thread to not block the loop
                loop = asyncio.get_event_loop()
                self._depth[priority] += 1
                try:
                    return await loop.run_in_executor(None, fn)
                finally:
                    self._depth[priority] -= 1

        return run_db_sync(_locked())

    def _route_background(self, step) -> str:
        """Delegate to the background adapter (arq)."""
        if self._bg is None:
            return f"[scheduler] Would queue background task: {step.tool} (no adapter)"
        return self._bg.enqueue(step.tool, step.arguments)

    # ── Depth counters (for ResourceSample) ───────────────────────────────

    def depths(self) -> dict[str, int]:
        return {
            "p0": self._depth[Priority.REALTIME],
            "p1": self._depth[Priority.INTERACTIVE],
            "p2": self._depth[Priority.BACKGROUND],
        }
