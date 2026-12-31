"""The desktop frontend (frontend/main.py) is just another /ws client — it
connects with the local loopback token, which resolves to the dummy
all-zero device id (mobile/IMPLEMENTATION_TRACKER.md's "local operator"
tier). It has no way to know whether a real phone is currently connected
unless the server tells it. This adds a `device_status` event, broadcast
to every connected client whenever a real (non-dummy) device
registers/unregisters, and sent to a client immediately on connect so it
doesn't have to wait for the next phone connect/disconnect to learn the
current state.

Same MockWebSocket-direct-call pattern as tests/test_client_migration.py.
"""
from __future__ import annotations

import asyncio
import json
import sys
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

TEST_LOCAL_TOKEN = "test-local-control-token-9f3a1c"

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "apps/api"))
sys.path.append(str(ROOT_DIR / "apps/agent"))
sys.path.append(str(ROOT_DIR))

import pytest

from apps.api.main import _mobile_device_status, websocket_endpoint  # noqa: E402
from friday_core.config import settings  # noqa: E402
from friday_core.database import Device, async_session_maker, run_db_sync  # noqa: E402
from friday_core.phone_hub import FastAPIPhoneHub, PhoneHubCore  # noqa: E402
from friday_core.security import create_access_token  # noqa: E402
from sqlalchemy import delete  # noqa: E402


class MockWebSocket:
    def __init__(self, token, host="127.0.0.1", receive_queue=None):
        self.client = MagicMock()
        self.client.host = host
        self.query_params = {}
        self.headers = {"sec-websocket-protocol": f"friday-auth-{token}"}
        self.sent_messages = []
        self._recv_idx = 0
        self._receive_queue = receive_queue or []

    async def accept(self):
        pass

    async def receive_json(self):
        if self._recv_idx >= len(self._receive_queue):
            await asyncio.sleep(1.5)
            raise asyncio.CancelledError("end_of_test")
        msg = self._receive_queue[self._recv_idx]
        self._recv_idx += 1
        return msg

    async def send_json(self, data):
        self.sent_messages.append(data)

    async def send_text(self, data):
        self.sent_messages.append(json.loads(data))

    async def close(self, code=1000, reason=""):
        pass


@pytest.fixture(autouse=True)
def clean_db():
    async def _clean():
        async with async_session_maker() as s:
            await s.execute(delete(Device))
            await s.commit()
    run_db_sync(_clean())
    yield
    run_db_sync(_clean())


def run(coro):
    return run_db_sync(coro)


async def _seed_device() -> uuid.UUID:
    device_id = uuid.uuid4()
    async with async_session_maker() as s:
        s.add(Device(
            id=device_id, name="pixel", device_key="x", scopes=["chat", "voice"], is_active=True,
        ))
        await s.commit()
    return device_id


# ── the plumbing itself: connected_device_ids / _mobile_device_status ──────

def test_connected_device_ids_reports_everything_registered():
    hub = PhoneHubCore()
    hub.register("00000000-0000-0000-0000-000000000000", object())
    hub.register("real-device-1", object())
    assert set(hub.connected_device_ids()) == {"00000000-0000-0000-0000-000000000000", "real-device-1"}


def test_mobile_device_status_excludes_the_local_hud_dummy_id():
    hub = PhoneHubCore()
    hub.register("00000000-0000-0000-0000-000000000000", object())
    with patch("apps.api.main.phone_hub", hub):
        status = _mobile_device_status()
    assert status == {"type": "device_status", "connected": False, "device_count": 0}


def test_mobile_device_status_counts_real_devices():
    hub = PhoneHubCore()
    hub.register("00000000-0000-0000-0000-000000000000", object())
    hub.register("real-device-1", object())
    hub.register("real-device-2", object())
    with patch("apps.api.main.phone_hub", hub):
        status = _mobile_device_status()
    assert status == {"type": "device_status", "connected": True, "device_count": 2}


# ── end to end over /ws ─────────────────────────────────────────────────────

def test_a_connecting_client_is_told_the_current_status_immediately():
    device_id = run(_seed_device())
    token = create_access_token(str(device_id), ["chat", "voice"])

    async def go():
        ws = MockWebSocket(token=token)
        with patch("apps.api.main.phone_hub", FastAPIPhoneHub()):
            try:
                await websocket_endpoint(ws)
            except asyncio.CancelledError:
                pass
        statuses = [m for m in ws.sent_messages if m.get("type") == "device_status"]
        assert len(statuses) >= 1
        # This connection is itself the only device present; it sees itself.
        assert statuses[0]["connected"] is True
        assert statuses[0]["device_count"] == 1

    run(go())


def test_the_desktop_hud_is_notified_when_a_real_phone_connects():
    device_id = run(_seed_device())
    phone_token = create_access_token(str(device_id), ["chat", "voice"])

    async def go():
        # Desktop connects first, using the local loopback token — resolves
        # to the dummy all-zero device id.
        desktop_ws = MockWebSocket(token=TEST_LOCAL_TOKEN)
        shared_hub = FastAPIPhoneHub()
        with patch.object(settings.phone, "token", TEST_LOCAL_TOKEN), \
                patch("apps.api.main.phone_hub", shared_hub):
            desktop_task = asyncio.create_task(websocket_endpoint(desktop_ws))
            await asyncio.sleep(0.05)

            # Now a real phone connects.
            phone_ws = MockWebSocket(token=phone_token)
            try:
                await asyncio.wait_for(websocket_endpoint(phone_ws), timeout=0.2)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass

            desktop_task.cancel()
            try:
                await desktop_task
            except (asyncio.CancelledError, Exception):
                pass

        statuses = [m for m in desktop_ws.sent_messages if m.get("type") == "device_status"]
        # At least the initial "nobody but me" status, plus an update once
        # the phone registers.
        assert any(s["connected"] is True and s["device_count"] == 1 for s in statuses)

    run(go())
