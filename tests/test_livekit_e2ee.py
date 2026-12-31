"""MOBILE-APP-ISSUE.MD P0 #10: E2EE on LiveKit media.

`/voice/token` mints a random per-room shared key and persists it
(tests/test_mobile_voice_token.py covers that half); the LiveKit worker
(apps/agent/main.py's `_load_room_encryption`) looks it up by room name
and builds the matching `rtc.E2EEOptions` before joining. This covers the
worker's half: it finds and uses the key when one exists, and fails open
(joins unencrypted rather than refusing the session) when it doesn't —
older clients or an unlucky race shouldn't just stop working.
"""
from __future__ import annotations

import pytest as _pytest

# the phone voice part is optional: uv sync --extra realtime
_pytest.importorskip("livekit")

import base64
import sys
import uuid
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "apps/api"))
sys.path.append(str(ROOT_DIR / "apps/agent"))
sys.path.append(str(ROOT_DIR))

from apps.agent.main import _load_room_encryption  # noqa: E402
from friday_core.database import LiveKitRoomKey, async_session_maker, run_db_sync  # noqa: E402
from sqlalchemy import delete  # noqa: E402
import datetime  # noqa: E402

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def clean_db():
    async def _clean():
        async with async_session_maker() as s:
            await s.execute(delete(LiveKitRoomKey))
            await s.commit()
    run_db_sync(_clean())
    yield
    run_db_sync(_clean())


def run(coro):
    return run_db_sync(coro)


async def _seed_key(room_name: str, key_bytes: bytes):
    async with async_session_maker() as s:
        s.add(LiveKitRoomKey(
            room_name=room_name,
            key_b64=base64.b64encode(key_bytes).decode("ascii"),
            expires_at=datetime.datetime.utcnow() + datetime.timedelta(minutes=10),
        ))
        await s.commit()


def test_finds_and_uses_the_key_minted_for_this_room():
    room_name = f"baymax-{uuid.uuid4().hex}"
    key_bytes = b"0" * 32
    run(_seed_key(room_name, key_bytes))

    options = run(_load_room_encryption(room_name))

    assert options is not None
    assert options.key_provider_options.shared_key == key_bytes


def test_a_different_rooms_key_is_not_returned():
    room_a = f"baymax-{uuid.uuid4().hex}"
    room_b = f"baymax-{uuid.uuid4().hex}"
    run(_seed_key(room_a, b"1" * 32))

    options = run(_load_room_encryption(room_b))

    assert options is None


def test_missing_key_fails_open_to_unencrypted():
    room_name = f"baymax-{uuid.uuid4().hex}"

    options = run(_load_room_encryption(room_name))

    assert options is None
