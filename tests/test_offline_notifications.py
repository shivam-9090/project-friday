from __future__ import annotations

import sys
import uuid
import asyncio
from pathlib import Path
from unittest.mock import MagicMock, patch

# Must not be one of the shipped placeholders — the server rejects those.
TEST_LOCAL_TOKEN = "test-local-control-token-9f3a1c"

# Add apps/api, apps/agent and workspace root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "apps/api"))
sys.path.append(str(ROOT_DIR))

from friday_core.database import run_db_sync, async_session_maker, Device, QueuedNotification
from apps.api.main import (
    websocket_endpoint,
    queue_notification,
    acknowledge_notification,
    NotificationQueueRequest
)

from fastapi import WebSocketDisconnect

class MockWebSocket:
    """Stand-in for a Starlette WebSocket.

    Credentials go in the `friday-auth-` subprotocol header, never the query
    string — the server rejects query-string tokens outright because they end
    up in access logs. `token=None` means "use the configured local token".
    """

    def __init__(self, token=None, host="127.0.0.1", receive_queue=None):
        from friday_core.config import settings

        if token is None:
            token = settings.phone.token
        self.client = MagicMock()
        self.client.host = host
        self.query_params = {}
        self.headers = {"sec-websocket-protocol": f"friday-auth-{token}"}
        self.sent_messages = []
        self._accepted = False
        self._closed = False
        self._recv_idx = 0
        self._receive_queue = receive_queue or []

    async def accept(self):
        self._accepted = True

    async def receive_json(self):
        if self._recv_idx >= len(self._receive_queue):
            raise WebSocketDisconnect()
        msg = self._receive_queue[self._recv_idx]
        self._recv_idx += 1
        return msg

    async def send_json(self, data):
        self.sent_messages.append(data)

    async def send_text(self, data):
        import json
        self.sent_messages.append(json.loads(data))

    async def close(self, code=1000, reason=""):
        self._closed = True


class MockGetMessage:
    def __init__(self):
        self.calls = 0
    async def __call__(self, *args, **kwargs):
        self.calls += 1
        if self.calls > 1:
            raise asyncio.CancelledError()
        # Sleep a tiny bit on the first call to let other tasks run
        await asyncio.sleep(0.01)
        return None


def test_offline_notifications_flow():
    dummy_uuid = "00000000-0000-0000-0000-000000000000"

    # 1. Clean DB and insert dummy device
    async def setup_db():
        from friday_core.database import init_db
        await init_db()
        from sqlalchemy import delete, select
        async with async_session_maker() as session:
            await session.execute(delete(QueuedNotification))
            # Keep devices table clean, but ensure dummy device is present
            stmt = select(Device).where(Device.id == uuid.UUID(dummy_uuid))
            res = await session.execute(stmt)
            dev = res.scalar_one_or_none()
            if not dev:
                dev = Device(
                    id=uuid.UUID(dummy_uuid),
                    name="dummy_device",
                    device_key="test_key"
                )
                session.add(dev)
            await session.commit()

    run_db_sync(setup_db())

    # 2. Queue notification when client is offline
    async def run_queue():
        req = NotificationQueueRequest(device_id=dummy_uuid, text="Low battery alert")
        async with async_session_maker() as session:
            return await queue_notification(req, current_device=None, db=session)

    res_queue = run_db_sync(run_queue())
    assert res_queue["status"] == "success"
    notif_id = res_queue["id"]

    # 3. Connect via WebSocket and check that notification is delivered
    async def run_ws_delivery():
        # Setup mock socket and queue an empty msg (or mock cancel immediately)
        ws = MockWebSocket(token=TEST_LOCAL_TOKEN)

        # Patch verify_token and event_bus/redis subscription to isolate the delivery query
        from unittest.mock import AsyncMock
        mock_pubsub = MagicMock()
        mock_pubsub.get_message = MockGetMessage()
        mock_pubsub.unsubscribe = AsyncMock()
        mock_pubsub.aclose = AsyncMock()

        with patch("apps.api.main.settings.phone.token", TEST_LOCAL_TOKEN), \
             patch("friday_core.event_bus.event_bus.subscribe", return_value=mock_pubsub):

            # Start websocket endpoint task
            try:
                await asyncio.wait_for(websocket_endpoint(ws), timeout=0.5)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                pass

            # Verify socket received the notification message
            assert len(ws.sent_messages) > 0
            notify_msg = next((m for m in ws.sent_messages if m.get("type") == "notify"), None)
            assert notify_msg is not None
            assert notify_msg["id"] == notif_id
            assert notify_msg["text"] == "Low battery alert"

    run_db_sync(run_ws_delivery())

    # 4. Acknowledge notification via WebSocket message
    async def run_ws_ack():
        # Queue the ack message to be sent by the mock websocket client
        ws = MockWebSocket(token=TEST_LOCAL_TOKEN, receive_queue=[
            {"type": "acknowledge", "id": notif_id}
        ])

        from unittest.mock import AsyncMock
        mock_pubsub = MagicMock()
        mock_pubsub.get_message = MockGetMessage()
        mock_pubsub.unsubscribe = AsyncMock()
        mock_pubsub.aclose = AsyncMock()

        with patch("apps.api.main.settings.phone.token", TEST_LOCAL_TOKEN), \
             patch("friday_core.event_bus.event_bus.subscribe", return_value=mock_pubsub):
            try:
                await asyncio.wait_for(websocket_endpoint(ws), timeout=0.5)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                pass

        # Verify notification status is marked delivered in DB
        from sqlalchemy import select
        async with async_session_maker() as session:
            stmt = select(QueuedNotification).where(QueuedNotification.id == uuid.UUID(notif_id))
            res = await session.execute(stmt)
            notif = res.scalar_one_or_none()
            assert notif is not None
            assert notif.delivered is True
            assert notif.delivered_at is not None

    run_db_sync(run_ws_ack())

    # 5. Clean / Queue another notification and acknowledge via REST API
    async def run_queue_2():
        req = NotificationQueueRequest(device_id=dummy_uuid, text="Mail received")
        async with async_session_maker() as session:
            return await queue_notification(req, current_device=None, db=session)

    res_queue_2 = run_db_sync(run_queue_2())
    notif_id_2 = res_queue_2["id"]

    async def run_rest_ack():
        async with async_session_maker() as session:
            return await acknowledge_notification(notif_id_2, current_device=None, db=session)

    res_ack_2 = run_db_sync(run_rest_ack())
    assert res_ack_2["status"] == "success"

    # Verify notification 2 status is marked delivered in DB
    async def verify_db_ack_2():
        from sqlalchemy import select
        async with async_session_maker() as session:
            stmt = select(QueuedNotification).where(QueuedNotification.id == uuid.UUID(notif_id_2))
            res = await session.execute(stmt)
            notif = res.scalar_one_or_none()
            assert notif is not None
            assert notif.delivered is True

    run_db_sync(verify_db_ack_2())
