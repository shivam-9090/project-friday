from __future__ import annotations

import pytest as _pytest

# the phone voice part is optional: uv sync --extra realtime
_pytest.importorskip("livekit")

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

# Must not be one of the shipped placeholders — the server rejects those.
TEST_LOCAL_TOKEN = "test-local-control-token-9f3a1c"

# Add apps/api, apps/agent and workspace root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "apps/api"))
sys.path.append(str(ROOT_DIR / "apps/agent"))
sys.path.append(str(ROOT_DIR))

from apps.api.main import websocket_endpoint
from apps.agent.main import FridayVoiceLLM, FridayLLMStream
from friday_core.config import settings
from friday_core.database import run_db_sync
from friday_core.event_bus import event_bus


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
            # Wait a small moment to let the background redis reader process events
            await asyncio.sleep(1.5)
            # Raise exception to exit loop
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


def test_websocket_legacy_commands_and_mappings():
    async def run_test():
        # Setup mock messages sent from the legacy client
        # 1. We test a "chat" command from legacy mobile
        # 2. We test a "text" command from legacy HUD
        client_msgs = [
            {"type": "chat", "text": "hello mobile client"},
            {"cmd": "text", "text": "hello hud client"}
        ]

        ws = MockWebSocket(token=TEST_LOCAL_TOKEN, receive_queue=client_msgs)

        # Mock orchestrator to prevent running actual LLM during test
        mock_orchestrator = MagicMock()
        mock_output = MagicMock()
        mock_output.display_text = "mock reply"
        mock_output.speech_text = "mock reply speech"
        mock_output.generation_id = "test-gen-id"
        mock_output.thinking = "some thinking"
        mock_output.continue_listening = True
        mock_orchestrator.process_turn.return_value = mock_output

        # Local control token — loopback-only, and never a shipped default.
        with patch.object(settings.phone, "token", TEST_LOCAL_TOKEN):
            with patch("apps.api.main.orchestrator", mock_orchestrator):
                try:
                    await websocket_endpoint(ws)
                except asyncio.CancelledError:
                    pass

        # Verify orchestrator was called with both commands
        assert mock_orchestrator.process_turn.call_count == 2

        # Verify events were published and converted to legacy layout for client
        # In the subscriber loop, the server subscribes to Redis and forwards events back.
        # We check if ws.sent_messages has the translated reply/heard events.
        print("SENT MESSAGES:", ws.sent_messages)
        heard_events = [m for m in ws.sent_messages if m.get("type") == "heard"]
        reply_events = [m for m in ws.sent_messages if m.get("type") == "reply"]

        assert len(heard_events) > 0
        assert len(reply_events) > 0

        # Verify text mappings
        assert any("hello mobile client" in m.get("text", "") for m in heard_events)
        assert any("mock reply" in m.get("text", "") for m in reply_events)
        await event_bus.close()

    run_db_sync(run_test())


def test_voice_agent_stream_event_publishing():
    async def run_test():
        # Test FridayLLMStream publishes events to the event bus when running a voice turn
        mock_orchestrator = MagicMock()
        mock_output = MagicMock()
        mock_output.display_text = "voice agent response"
        mock_output.speech_text = "voice agent response speech"
        mock_output.generation_id = "voice-gen-id"
        mock_output.thinking = "voice agent thinking"
        mock_orchestrator.process_turn.return_value = mock_output

        # Mock livekit ChatContext via simple object structure
        mock_msg = MagicMock()
        mock_msg.role = "user"
        mock_msg.content = "hello voice agent"
        chat_ctx = MagicMock()
        chat_ctx.messages = [mock_msg]

        llm_inst = FridayVoiceLLM(mock_orchestrator)
        stream = FridayLLMStream(llm_inst, mock_orchestrator, chat_ctx)

        # We subscribe to the event bus first to verify that events are published
        pubsub = await event_bus.subscribe()
        await pubsub.get_message(ignore_subscribe_messages=True)

        # Run stream _run in task
        await stream._run()

        # Let's read events from Redis pubsub
        events = []
        for _ in range(4): # Read up to 4 messages
            msg = await pubsub.get_message(ignore_subscribe_messages=True, timeout=1.0)
            if msg and msg.get("type") == "message":
                events.append(json.loads(msg["data"]))

        await pubsub.unsubscribe()
        await pubsub.aclose()
        await event_bus.close()

        # Verify we received user_turn_committed and agent_final events
        assert any(e.get("event_type") == "user_turn_committed" for e in events)
        assert any(e.get("event_type") == "agent_final" for e in events)

        # Verify values
        user_committed = next(e for e in events if e.get("event_type") == "user_turn_committed")
        assert user_committed["payload"]["text"] == "hello voice agent"

        agent_final = next(e for e in events if e.get("event_type") == "agent_final")
        assert agent_final["payload"]["display_text"] == "voice agent response"

    run_db_sync(run_test())
