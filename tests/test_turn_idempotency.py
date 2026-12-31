"""mobile/IMPLEMENTATION_TRACKER.md M2: "Persist pending outbound turns with
idempotency keys and exactly-one terminal delivery state."

If the same client-generated `turn_id` is ever delivered twice over `/ws`
(e.g. a client-side retry after a dropped ack, or a WebSocket message
redelivered by a lower layer), the orchestrator must not run a second time
— that would re-execute any tool calls the turn made (send an email twice,
etc). The second delivery replays the stored terminal reply instead.

Follows this repo's established pattern for exercising the WS endpoint
(tests/test_client_migration.py): call `websocket_endpoint` directly with a
minimal `MockWebSocket` stand-in and a mocked orchestrator, no real network.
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

from apps.api.main import websocket_endpoint  # noqa: E402
from friday_core.config import settings  # noqa: E402
from friday_core.database import ProcessedTurn, run_db_sync, async_session_maker  # noqa: E402
from friday_core.event_bus import event_bus  # noqa: E402
from sqlalchemy import delete  # noqa: E402


class MockWebSocket:
    def __init__(self, token=None, host="127.0.0.1", receive_queue=None):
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
        self._closed = True


@pytest.fixture(autouse=True)
def clean_db():
    async def _clean():
        async with async_session_maker() as s:
            await s.execute(delete(ProcessedTurn))
            await s.commit()
    run_db_sync(_clean())
    yield
    run_db_sync(_clean())


def _mock_orchestrator(display_text="mock reply"):
    mock_orchestrator = MagicMock()
    mock_output = MagicMock()
    mock_output.display_text = display_text
    mock_output.speech_text = display_text + " speech"
    mock_output.generation_id = "test-gen-id"
    mock_output.thinking = "some thinking"
    mock_output.continue_listening = False
    mock_orchestrator.process_turn.return_value = mock_output
    return mock_orchestrator


def test_a_duplicate_turn_id_does_not_reprocess():
    turn_id = f"dup-{uuid.uuid4()}"

    async def run_test():
        client_msgs = [
            {"type": "chat", "text": "send the email", "turn_id": turn_id},
            {"type": "chat", "text": "send the email", "turn_id": turn_id},  # exact retry
        ]
        ws = MockWebSocket(token=TEST_LOCAL_TOKEN, receive_queue=client_msgs)
        mock_orchestrator = _mock_orchestrator()

        with patch.object(settings.phone, "token", TEST_LOCAL_TOKEN):
            with patch("apps.api.main.orchestrator", mock_orchestrator):
                try:
                    await websocket_endpoint(ws)
                except asyncio.CancelledError:
                    pass

        # The orchestrator (and therefore any tool call it makes) must run
        # exactly once, even though the same turn_id arrived twice.
        assert mock_orchestrator.process_turn.call_count == 1

        # The second delivery still gets a reply — the replayed terminal
        # result, not silence.
        reply_texts = [m.get("text") for m in ws.sent_messages if m.get("type") == "reply"]
        assert reply_texts.count("mock reply") >= 2
        await event_bus.close()

    run_db_sync(run_test())


def test_different_turn_ids_both_process_normally():
    turn_a = f"a-{uuid.uuid4()}"
    turn_b = f"b-{uuid.uuid4()}"

    async def run_test():
        client_msgs = [
            {"type": "chat", "text": "first", "turn_id": turn_a},
            {"type": "chat", "text": "second", "turn_id": turn_b},
        ]
        ws = MockWebSocket(token=TEST_LOCAL_TOKEN, receive_queue=client_msgs)
        mock_orchestrator = _mock_orchestrator()

        with patch.object(settings.phone, "token", TEST_LOCAL_TOKEN):
            with patch("apps.api.main.orchestrator", mock_orchestrator):
                try:
                    await websocket_endpoint(ws)
                except asyncio.CancelledError:
                    pass

        assert mock_orchestrator.process_turn.call_count == 2
        await event_bus.close()

    run_db_sync(run_test())


def test_processed_turn_is_persisted_with_the_terminal_result():
    turn_id = f"persist-{uuid.uuid4()}"

    async def run_test():
        client_msgs = [{"type": "chat", "text": "hello", "turn_id": turn_id}]
        ws = MockWebSocket(token=TEST_LOCAL_TOKEN, receive_queue=client_msgs)
        mock_orchestrator = _mock_orchestrator(display_text="stored reply")

        with patch.object(settings.phone, "token", TEST_LOCAL_TOKEN):
            with patch("apps.api.main.orchestrator", mock_orchestrator):
                try:
                    await websocket_endpoint(ws)
                except asyncio.CancelledError:
                    pass
        await event_bus.close()

    run_db_sync(run_test())

    async def fetch():
        async with async_session_maker() as s:
            return await s.get(ProcessedTurn, turn_id)
    row = run_db_sync(fetch())
    assert row is not None
    assert row.display_text == "stored reply"


def test_a_message_without_a_turn_id_is_never_deduplicated():
    """No turn_id means there's nothing to key idempotency on — every such
    message must be processed (matches pre-existing legacy client behavior)."""

    async def run_test():
        client_msgs = [
            {"type": "chat", "text": "no turn id here"},
            {"type": "chat", "text": "no turn id here"},
        ]
        ws = MockWebSocket(token=TEST_LOCAL_TOKEN, receive_queue=client_msgs)
        mock_orchestrator = _mock_orchestrator()

        with patch.object(settings.phone, "token", TEST_LOCAL_TOKEN):
            with patch("apps.api.main.orchestrator", mock_orchestrator):
                try:
                    await websocket_endpoint(ws)
                except asyncio.CancelledError:
                    pass

        assert mock_orchestrator.process_turn.call_count == 2
        await event_bus.close()

    run_db_sync(run_test())
