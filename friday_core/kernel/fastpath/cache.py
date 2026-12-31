"""friday_core/kernel/fastpath/cache.py

FastPath Cache — stores and retrieves compiled FBCPrograms.

Uses a two-tier cache:
1. Redis (hot in-memory cache)
2. Local filesystem (.fbc binary files)

Invalidates automatically if tool schemas, policy version, or program version changes
via FBCProgram.cache_key().
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

from friday_core.kernel.fvpu.program import FBCProgram

logger = logging.getLogger("friday.fastpath.cache")


class FastPathCache:
    """Manages compiled FBCProgram storage in Redis and local disk."""

    def __init__(
        self,
        local_dir: str | Path,
        redis_pool: Any = None,
        secret: str = "",
        expected_schema_hash: str | None = None,
        expected_policy_version: str | None = None,
    ) -> None:
        """
        Args:
            local_dir: Local directory path to store .fbc files.
            redis_pool: Optional Arq/Redis pool.
            secret: Signing secret for verification.
        """
        self.local_dir = Path(local_dir)
        self.local_dir.mkdir(parents=True, exist_ok=True)
        self._redis = redis_pool
        self._secret = secret
        self._expected_schema_hash = expected_schema_hash
        self._expected_policy_version = expected_policy_version
        self._compatibility_lock = threading.RLock()

    def set_compatibility(self, schema_hash: str, policy_version: str) -> None:
        """Set the metadata required for a cached program to remain executable."""
        with self._compatibility_lock:
            self._expected_schema_hash = schema_hash
            self._expected_policy_version = policy_version

    def _compatible(self, program: FBCProgram) -> bool:
        with self._compatibility_lock:
            if (
                self._expected_schema_hash is not None
                and program.tool_schema_hash != self._expected_schema_hash
            ):
                return False
            if (
                self._expected_policy_version is not None
                and program.policy_version != self._expected_policy_version
            ):
                return False
            return True

    def get(self, name: str, device_type: str = "pc") -> FBCProgram | None:
        """Retrieve a compiled program by name, checking Redis first then local disk."""
        # 1. Try Redis first if connected
        if self._redis is not None:
            try:
                # We query Redis using run_db_sync
                from friday_core.database import run_db_sync
                
                async def _get():
                    # We store serialized program bytes in Redis under the name
                    key = f"fbc:prog:{name}"
                    return await self._redis.get(key)
                
                raw_bytes = run_db_sync(_get())
                if raw_bytes:
                    prog = FBCProgram.from_bytes(raw_bytes, secret=self._secret, verify=True)
                    if self._compatible(prog):
                        logger.debug(f"[fastpath] Redis hit for program '{name}'")
                        return prog
                    logger.info(f"[fastpath] Invalidating stale Redis program '{name}'")
                    self.invalidate(name)
            except Exception as e:  # noqa: BLE001
                logger.warning(f"[fastpath] Redis get failed for '{name}': {e}")

        # 2. Fall back to local file
        file_path = self.local_dir / f"{name}.fbc"
        if file_path.exists():
            try:
                prog = FBCProgram.load(file_path, secret=self._secret, verify=True)
                if not self._compatible(prog):
                    logger.info(f"[fastpath] Invalidating stale local program '{name}'")
                    self.invalidate(name)
                    return None
                logger.debug(f"[fastpath] Local disk hit for program '{name}'")
                
                # Re-fill Redis if it was missing
                if self._redis is not None:
                    self._save_redis_async(name, prog)
                return prog
            except Exception as e:  # noqa: BLE001
                logger.warning(f"[fastpath] Local load failed for '{name}': {e}")

        return None

    def set(self, name: str, program: FBCProgram) -> None:
        """Store a compiled program to local disk and Redis."""
        # 1. Save to disk
        file_path = self.local_dir / f"{name}.fbc"
        try:
            program.save(file_path, secret=self._secret)
            logger.info(f"[fastpath] Saved program '{name}' to {file_path}")
        except Exception as e:  # noqa: BLE001
            logger.error(f"[fastpath] Disk save failed for '{name}': {e}")
            return

        # 2. Save to Redis
        if self._redis is not None:
            self._save_redis_async(name, program)

    def invalidate(self, name: str) -> None:
        """Remove a program from both Redis and disk."""
        # Disk removal
        file_path = self.local_dir / f"{name}.fbc"
        if file_path.exists():
            try:
                file_path.unlink()
                logger.info(f"[fastpath] Deleted local program '{name}'")
            except Exception as e:  # noqa: BLE001
                logger.error(f"[fastpath] Disk delete failed for '{name}': {e}")

        # Redis removal
        if self._redis is not None:
            from friday_core.database import run_db_sync
            async def _del():
                await self._redis.delete(f"fbc:prog:{name}")
            try:
                run_db_sync(_del())
            except Exception as e:  # noqa: BLE001
                logger.warning(f"[fastpath] Redis delete failed for '{name}': {e}")

    def _save_redis_async(self, name: str, program: FBCProgram) -> None:
        from friday_core.database import run_db_sync
        async def _set():
            key = f"fbc:prog:{name}"
            # Cache for 24 hours
            await self._redis.set(key, program.to_bytes(self._secret), ex=86400)
        try:
            run_db_sync(_set())
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[fastpath] Redis set failed for '{name}': {e}")
