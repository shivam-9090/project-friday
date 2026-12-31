"""tests/kernel/test_phone_hub.py

Unit tests for FastAPIPhoneHub and unified WebSocket messaging.
"""
from __future__ import annotations

import asyncio
import sys
import threading
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR / "backend"))
sys.path.insert(0, str(ROOT_DIR))

from friday_core.phone_hub import FastAPIPhoneHub


def test_phone_hub_registration():
    hub = FastAPIPhoneHub()
    mock_ws = MagicMock()

    assert not hub.connected

    hub.register("device_123", mock_ws)
    assert hub.connected
    assert hub._connections["device_123"] == mock_ws

    hub.unregister("device_123")
    assert not hub.connected


def test_phone_hub_handles_state_snapshot():
    hub = FastAPIPhoneHub()

    snapshot = {
        "type": "state",
        "battery": 82,
        "charging": True,
        "current_app": "Spotify",
        "screen_on": True,
        "location": "office",
        "notifications": [
            {"app": "WhatsApp", "title": "John", "text": "hey there"}
        ]
    }

    hub.handle_message("device_123", snapshot)

    assert hub.state["battery"] == 82
    assert hub.state["charging"] is True
    assert hub.state["current_app"] == "Spotify"
    assert hub.state["screen_on"] is True
    assert hub.state["location"] == "office"

    # Assert notification added
    assert len(hub.notifications) == 1
    assert hub.notifications[0]["app"] == "WhatsApp"
    assert hub.notifications[0]["title"] == "John"
    assert hub.notifications[0]["text"] == "hey there"

    # Verify status text
    status = hub.status_text()
    assert "battery 82% (charging)" in status
    assert "current app Spotify" in status
    assert "location office" in status


def test_phone_hub_synchronous_command():
    hub = FastAPIPhoneHub()
    mock_ws = AsyncMock()

    # Start the event loop in a background thread so run_coroutine_threadsafe works
    loop = asyncio.new_event_loop()
    t = threading.Thread(target=loop.run_forever, daemon=True)
    t.start()

    hub._loop = loop
    hub.register("device_123", mock_ws)

    # We mock send_json to simulate the client responding after 50ms
    orig_send_to_all = hub.send_to_all

    def mock_send(msg):
        # Retrieve the assigned command ID
        cmd_id = msg.get("id")
        # Start a thread to simulate client response
        def respond():
            import time
            time.sleep(0.05)
            hub.handle_message("device_123", {
                "type": "result",
                "id": cmd_id,
                "text": "opened_app_ok"
            })
        threading.Thread(target=respond, daemon=True).start()
        return orig_send_to_all(msg)

    hub.send_to_all = mock_send

    try:
        # Run the command synchronously (which waits on thread event)
        res = hub.command({"type": "open_app", "name": "VSCode"}, timeout=2.0)
        assert res == "opened_app_ok"
    finally:
        loop.call_soon_threadsafe(loop.stop)
        t.join(timeout=1.0)
        loop.close()
