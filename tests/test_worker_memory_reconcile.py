from __future__ import annotations

import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

# Add backend and workspace root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))
sys.path.append(str(ROOT_DIR))

import pytest
from friday_core.database import run_db_sync
from apps.worker.main import memory_reconcile_tick, WorkerSettings

# memory_reconcile_tick is the worker-side twin of assistant.py's scheduler
# reconciliation: the worker has its OWN Memory instance (on_startup), so this
# is what keeps the vault <-> Postgres <-> ChromaDB reconciled in a headless
# deployment where no desktop Baymax process (and its scheduler loop) is even
# running.


def _ctx(memory=None, reconcile_interval_hours=6, last_reconcile=None):
    cfg = MagicMock()
    cfg.memory.reconcile_interval_hours = reconcile_interval_hours
    ctx = {"memory": memory, "cfg": cfg}
    if last_reconcile is not None:
        ctx["_last_memory_reconcile"] = last_reconcile
    return ctx


def test_reconciles_on_first_tick():
    memory = MagicMock()
    memory.reconcile_drift.return_value = {
        "drifted": [], "orphaned": [], "reindexed": 0, "orphans_cleared": 0,
    }
    ctx = _ctx(memory=memory)

    run_db_sync(memory_reconcile_tick(ctx))

    memory.reconcile_drift.assert_called_once()
    assert "_last_memory_reconcile" in ctx


def test_skips_when_interval_has_not_elapsed():
    memory = MagicMock()
    ctx = _ctx(memory=memory, reconcile_interval_hours=6, last_reconcile=time.monotonic())

    run_db_sync(memory_reconcile_tick(ctx))

    memory.reconcile_drift.assert_not_called()


def test_reconciles_again_once_interval_has_elapsed():
    memory = MagicMock()
    memory.reconcile_drift.return_value = {
        "drifted": [], "orphaned": [], "reindexed": 0, "orphans_cleared": 0,
    }
    long_ago = time.monotonic() - 999999
    ctx = _ctx(memory=memory, reconcile_interval_hours=6, last_reconcile=long_ago)

    run_db_sync(memory_reconcile_tick(ctx))

    memory.reconcile_drift.assert_called_once()


def test_skips_when_interval_is_zero_or_less():
    memory = MagicMock()
    ctx = _ctx(memory=memory, reconcile_interval_hours=0)

    run_db_sync(memory_reconcile_tick(ctx))

    memory.reconcile_drift.assert_not_called()


def test_noop_when_memory_or_cfg_missing_from_ctx():
    run_db_sync(memory_reconcile_tick({}))  # must not raise
    run_db_sync(memory_reconcile_tick({"memory": MagicMock()}))  # cfg missing


def test_does_not_raise_when_reconcile_drift_itself_fails():
    memory = MagicMock()
    memory.reconcile_drift.side_effect = RuntimeError("simulated DB hiccup")
    ctx = _ctx(memory=memory)

    run_db_sync(memory_reconcile_tick(ctx))  # must not raise

    memory.reconcile_drift.assert_called_once()


def test_worker_registers_memory_reconcile_tick():
    """Guard the wiring, same as the equivalent nightops_tick guard test —
    a tick function existing but never being scheduled was exactly the
    original NightOps bug this session started with."""
    assert memory_reconcile_tick in WorkerSettings.functions
    cron_funcs = [getattr(c, "coroutine", None) for c in WorkerSettings.cron_jobs]
    assert memory_reconcile_tick in cron_funcs, "memory_reconcile_tick is not scheduled by any cron job"
