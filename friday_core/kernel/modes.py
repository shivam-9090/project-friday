"""friday_core/kernel/modes.py

Operating Modes for the Friday Cognitive Runtime.

Defines the four modes:
- LOCAL: you are at the PC; normal capabilities.
- AWAY: durable remote work with stricter approvals (e.g. R1 requires approval).
- LOCKED: monitor and report only (no mutations allowed).
- EMERGENCY: cancel execution and disable mutation tools.

Mode is persisted in Redis for fast read access across different components.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from enum import Enum
from typing import Any

logger = logging.getLogger("friday.kernel.modes")


class OperatingMode(str, Enum):
    LOCAL = "LOCAL"
    AWAY = "AWAY"
    LOCKED = "LOCKED"
    EMERGENCY = "EMERGENCY"


class ModeManager:
    """Manages the current active operating mode of Friday."""

    def __init__(self, redis_pool: Any = None) -> None:
        self._redis = redis_pool
        self._default_mode = os.getenv("FRIDAY_DEFAULT_MODE", "LOCAL").upper()
        if self._default_mode not in OperatingMode.__members__:
            self._default_mode = "LOCAL"

        # get_mode() is called at least once per tool call in enforce mode —
        # every single tool call was paying a synchronous Redis round-trip
        # purely to check a value that changes maybe a few times a day. A
        # short in-process cache removes that from the hot path. This is safe
        # for EMERGENCY specifically because stopping IN-FLIGHT work does not
        # depend on get_mode() at all — ExecutionKernel subscribes to a
        # separate Redis pub/sub channel (friday:emergency_cancel) and kills
        # running processes immediately regardless of this cache. The cache
        # only affects how soon a NEW tool call sees a freshly changed mode.
        self._cache_ttl = float(os.getenv("FRIDAY_MODE_CACHE_TTL_S", "2.0"))
        self._cache_lock = threading.Lock()
        self._cached_mode: OperatingMode | None = None
        self._cached_at: float = 0.0

    async def _get_redis(self) -> Any:
        if self._redis is not None:
            return self._redis
        try:
            from friday_core.queue import get_redis_pool
            return await get_redis_pool()
        except Exception:  # noqa: BLE001
            return None

    async def _close_owned_redis(self, redis: Any) -> None:
        """Close pools created by this manager; injected pools remain caller-owned."""
        if self._redis is not None or redis is None:
            return
        close = getattr(redis, "aclose", None) or getattr(redis, "close", None)
        if close is not None:
            await close()

    def get_mode(self) -> OperatingMode:
        """Get the current active operating mode (short-TTL cached)."""
        now = time.monotonic()
        with self._cache_lock:
            if self._cached_mode is not None and (now - self._cached_at) < self._cache_ttl:
                return self._cached_mode

        from friday_core.database import run_db_sync
        async def _get():
            redis = await self._get_redis()
            try:
                if redis is None:
                    return OperatingMode(self._default_mode)
                val = await redis.get("friday:operating_mode")
                if val:
                    # redis_pool is caller-injected (ExecutionKernel/tests) — some
                    # clients are configured with decode_responses=True (str),
                    # others (arq's default pool, used by every real call site
                    # today) return bytes. A hardcoded val.decode() would raise
                    # AttributeError on a str client; that gets silently caught
                    # below and this FAILS OPEN to the default (LOCAL) mode —
                    # exactly the wrong direction for a manager that also gates
                    # LOCKED/EMERGENCY. Handle both representations explicitly.
                    mode_str = (val.decode() if isinstance(val, (bytes, bytearray)) else str(val)).upper()
                    if mode_str in OperatingMode.__members__:
                        return OperatingMode(mode_str)
                return OperatingMode(self._default_mode)
            finally:
                await self._close_owned_redis(redis)

        try:
            mode = run_db_sync(_get())
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[modes] Failed to read mode from Redis: {e}")
            mode = OperatingMode(self._default_mode)

        with self._cache_lock:
            self._cached_mode = mode
            self._cached_at = now
        return mode

    def set_mode(self, mode: OperatingMode | str) -> None:
        """Set the active operating mode."""
        if isinstance(mode, str):
            mode = mode.upper()
            if mode not in OperatingMode.__members__:
                raise ValueError(f"Invalid operating mode: {mode}")
            mode = OperatingMode(mode)

        logger.info(f"[modes] Changing operating mode to {mode.value}")

        # If entering EMERGENCY mode, trigger cancellation
        if mode == OperatingMode.EMERGENCY:
            self._trigger_emergency_cancellation()

        from friday_core.database import run_db_sync
        async def _set():
            redis = await self._get_redis()
            try:
                if redis is not None:
                    await redis.set("friday:operating_mode", mode.value)
            finally:
                await self._close_owned_redis(redis)
        try:
            run_db_sync(_set())
        except Exception as e:  # noqa: BLE001
            logger.error(f"[modes] Failed to set mode in Redis: {e}")

        # Update the local cache immediately so THIS process's next get_mode()
        # sees the change right away rather than waiting out the TTL. Other
        # processes still pick it up within _cache_ttl seconds via Redis.
        with self._cache_lock:
            self._cached_mode = mode
            self._cached_at = time.monotonic()

    def _trigger_emergency_cancellation(self) -> None:
        """Trigger emergency cancellation of all running tasks."""
        logger.warning("[modes] EMERGENCY mode activated! Cancelling all executions.")
        # Publishes an emergency cancel event to the event bus
        from friday_core.database import run_db_sync
        async def _publish():
            redis = await self._get_redis()
            try:
                if redis is not None:
                    await redis.publish("friday:emergency_cancel", "1")
            finally:
                await self._close_owned_redis(redis)
        try:
            run_db_sync(_publish())
        except Exception as e:  # noqa: BLE001
            logger.error(f"[modes] Failed to publish emergency cancel: {e}")
