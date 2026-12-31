"""Shared fixtures.

The capture device (P1.2.1) is deliberately process-wide and deliberately
stays open across turns — which means it also stays open across tests unless
something tears it down. A stream installed by one test, still holding a fake
device that stopped delivering frames, is a later test blocking on a
subscription that will never produce audio. The same shape as the shared-Redis
incident: process-wide state that outlives the thing that created it.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

# Several tests empty whole tables. They must never do that to the database that
# holds someone's real memories, so every test run uses a database of its own.
# This has to be set before anything imports friday_core.config.
os.environ["POSTGRES_DB"] = "friday_test"
# Same for the shortcuts she learns, which normally live in ~/.friday.
os.environ["FRIDAY_HOME"] = tempfile.mkdtemp(prefix="friday-tests-")

# Starting the API in a test must not start real add-on servers.
os.environ["FRIDAY_MCP"] = "off"

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / "backend"))

from friday import config as _config  # noqa: E402

# Tests check the settings that ship with the project, not the ones install.sh
# wrote for this computer.
_config.LOCAL_CONFIG = ROOT / "backend" / "no-local-config-in-tests.yaml"


@pytest.fixture(scope="session", autouse=True)
def _database_tables():
    """Create the test database and its tables; the API normally does the tables."""
    from friday_core.config import settings
    from friday_core.database import init_db, run_db_sync

    async def prepare():
        import asyncpg

        db = settings.db
        assert db.db == "friday_test", "tests must not touch the real database"
        conn = await asyncpg.connect(host=db.host, port=db.port, user=db.user,
                                     password=db.password, database="postgres")
        try:
            if not await conn.fetchval("SELECT 1 FROM pg_database WHERE datname = $1", db.db):
                await conn.execute(f'CREATE DATABASE "{db.db}"')
        finally:
            await conn.close()
        await init_db()

    try:
        run_db_sync(prepare())
    except Exception as e:  # noqa: BLE001 - tests without a database still run
        print(f"[tests] no database: {type(e).__name__}: {e}")


@pytest.fixture(autouse=True)
def _release_the_microphone():
    from friday_core.realtime.capture import reset

    reset()
    yield
    reset()


class ScriptedDevice:
    """A capture device that replays a fixed script and then goes away.

    Deterministic on purpose: every frame is delivered before the consumer
    starts reading, so ordering does not depend on thread scheduling. Once the
    script is exhausted the device closes, which ends the consumer's loop the
    same way a real device disappearing does.
    """

    def __init__(self, frames, callback, blocksize):
        self.frames = list(frames)
        self.callback = callback
        self.blocksize = blocksize
        self.started = False
        self.stopped = False
        self.closed = False
        self.stream = None

    def start(self):
        self.started = True
        for frame in self.frames:
            self.callback(frame, len(frame), None, None)
        if self.stream is not None:
            self.stream.close()          # script over — the device is gone

    def stop(self):
        self.stopped = True

    def close(self):
        self.closed = True


def scripted_capture(frames, *, sample_rate=16000, blocksize=512):
    """Install a shared CaptureStream that plays `frames` and then closes."""
    from friday_core.realtime.capture import CaptureStream, install

    cell: list = []

    def _factory(*, samplerate, blocksize, channels, callback):
        device = ScriptedDevice(frames, callback, blocksize)
        device.stream = cell[0]
        return device

    stream = CaptureStream(sample_rate=sample_rate, blocksize=blocksize,
                           queue_frames=len(frames) + 64, open_stream=_factory)
    cell.append(stream)
    install(stream)
    return stream


def has_commit(rev: str) -> bool:
    """Some tests replay a real regression from this project's older history,
    which a normal public clone does not contain."""
    return subprocess.run(["git", "cat-file", "-e", rev], cwd=ROOT,
                          capture_output=True).returncode == 0


needs_old_history = pytest.mark.skipif(
    not has_commit("c908dea~1"), reason="needs the project's older git history")
