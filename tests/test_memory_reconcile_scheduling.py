from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

# Add backend and workspace root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))
sys.path.append(str(ROOT_DIR))

from friday.assistant import Baymax

# Memory.reconcile_drift() (Postgres pgvector <-> ChromaDB dual-write drift)
# was implemented and tested in isolation, but nothing ever called it — it
# just sat there as an unused method. These tests confirm the scheduler loop
# (the same background thread that already runs morning/night chief routines
# and reminders) now calls it periodically, without needing a full Baymax
# instance (which would require real STT/TTS/Ollama wiring).


def _fake_baymax(memory=None, reconcile_interval_hours=6):
    fake = Baymax.__new__(Baymax)  # skip __init__, only exercise _scheduler_loop
    fake.cfg = MagicMock()
    fake.cfg.chief.morning_brief_at = ""
    fake.cfg.chief.night_report_at = ""
    fake.cfg.chief.weekly_review_at = ""
    fake.cfg.redis.host = "127.0.0.1"
    fake.cfg.redis.port = 1  # nothing listens here -> "connection refused", caught harmlessly
    fake.cfg.memory.reconcile_interval_hours = reconcile_interval_hours
    fake.chief = MagicMock()
    fake.chief.due_reminders.return_value = []
    fake.chief.focus_elapsed.return_value = None
    fake.memory = memory
    fake._sched_on = True
    fake._speak = MagicMock()
    return fake


def _run_one_iteration(fake):
    t = threading.Thread(target=Baymax._scheduler_loop, args=(fake,), daemon=True)
    t.start()
    time.sleep(0.5)   # let the first loop body run (redis connect fails fast)
    fake._sched_on = False
    return t


def test_scheduler_calls_reconcile_drift_when_memory_enabled():
    memory = MagicMock()
    memory.reconcile_drift.return_value = {
        "drifted": [], "orphaned": [], "reindexed": 0, "orphans_cleared": 0,
    }
    fake = _fake_baymax(memory=memory)

    _run_one_iteration(fake)

    memory.reconcile_drift.assert_called_once()


def test_scheduler_skips_reconcile_when_memory_is_disabled():
    # self.memory is None when cfg.memory.enabled is false — must not crash
    # or attempt anything.
    fake = _fake_baymax(memory=None)

    _run_one_iteration(fake)  # would raise if it tried to call .reconcile_drift() on None


def test_scheduler_still_reconciles_when_background_worker_is_active():
    """Regression: reconcile_drift() was originally wired in AFTER the
    worker_active check/continue below it. That check exists so only one of
    {this loop, the background arq worker's cron} fires reminders/routines —
    the worker sends a Redis heartbeat specifically so this loop backs off.
    Reconciliation has nothing to do with that handoff, but living after the
    check meant it silently never ran at all whenever the worker (the normal
    production setup) was active. Must fire regardless of worker_active."""
    memory = MagicMock()
    memory.reconcile_drift.return_value = {
        "drifted": [], "orphaned": [], "reindexed": 0, "orphans_cleared": 0,
    }
    fake = _fake_baymax(memory=memory)

    fake_redis_client = MagicMock()
    fake_redis_client.get.return_value = "active"  # simulates the worker's heartbeat

    with patch("redis.Redis", return_value=fake_redis_client):
        _run_one_iteration(fake)

    memory.reconcile_drift.assert_called_once()


def test_scheduler_skips_reconcile_when_interval_is_zero_or_less():
    memory = MagicMock()
    fake = _fake_baymax(memory=memory, reconcile_interval_hours=0)

    _run_one_iteration(fake)

    memory.reconcile_drift.assert_not_called()


def test_scheduler_logs_but_does_not_crash_when_reconcile_drift_raises():
    memory = MagicMock()
    memory.reconcile_drift.side_effect = RuntimeError("simulated DB hiccup")
    fake = _fake_baymax(memory=memory)

    t = _run_one_iteration(fake)
    # if the exception had propagated, the thread would have died and this
    # join would return immediately with the thread already dead; either way
    # the test process itself must not crash.
    t.join(timeout=2.0)
    memory.reconcile_drift.assert_called_once()
