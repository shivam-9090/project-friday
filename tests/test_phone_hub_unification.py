"""Tests for unifying the two phone hubs onto one shared implementation.

Before this, backend/friday/phone.py::PhoneHub and
friday_core/phone_hub.py::FastAPIPhoneHub were two INDEPENDENT
reimplementations of the same state/notification/command-tracking logic —
which is exactly how the standalone hub kept a query-string-token auth path
alive for months after the ASGI one was hardened. They now share
PhoneHubCore; each subclass only supplies its own transport (raw `websockets`
vs ASGI `send_json`).

Along the way this surfaced a real, separate latent bug: `command()`'s
per-command id tracking (used so more than one in-flight command can be
waited on at once) requires the phone to echo the command's `id` back in its
`result` reply — and the Android app never did that, for EITHER hub. Fixed
in FridayService.kt; pinned here on the Python side by exercising the same
contract PhoneHubCore expects.
"""
from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))
sys.path.append(str(ROOT_DIR))


# ── Shared core: identical behavior from both subclasses ───────────────────

def test_both_hubs_share_the_same_core_implementation():
    from friday.phone import PhoneHub
    from friday_core.phone_hub import FastAPIPhoneHub, PhoneHubCore

    assert issubclass(PhoneHub, PhoneHubCore)
    assert issubclass(FastAPIPhoneHub, PhoneHubCore)
    # Guard against a future edit re-duplicating status_text/notifications_text
    # inside one subclass instead of using the shared one.
    assert "status_text" not in PhoneHub.__dict__
    assert "notifications_text" not in PhoneHub.__dict__
    assert "handle_message" not in PhoneHub.__dict__
    assert "status_text" not in FastAPIPhoneHub.__dict__


def test_status_text_identical_across_both_hubs():
    from friday_core.phone_hub import PhoneHubCore

    core = PhoneHubCore()
    assert core.status_text() == "phone not connected. open the friday companion app and tap connect."

    core.state = {"battery": 42, "charging": True, "current_app": "spotify", "screen_on": True}
    core._connections["dev1"] = object()
    assert core.status_text() == "battery 42% (charging), current app spotify, screen on"


def test_notification_flows_through_chief_and_callback():
    chief = MagicMock()
    seen = []
    from friday_core.phone_hub import PhoneHubCore

    core = PhoneHubCore(chief=chief, on_notification=seen.append)
    core._add_notification({"app": "WhatsApp", "title": "Mom", "text": "call me"})

    assert len(core.notifications) == 1
    assert seen and seen[0]["app"] == "WhatsApp"
    chief.log.assert_called_once()


def test_notification_callback_failure_does_not_propagate():
    chief = MagicMock()

    def bad_callback(item):
        raise RuntimeError("boom")

    from friday_core.phone_hub import PhoneHubCore
    core = PhoneHubCore(chief=chief, on_notification=bad_callback)
    core._add_notification({"app": "X", "title": "Y", "text": "Z"})  # must not raise


# ── PhoneHub (backend/friday/phone.py) — auth + chat routing ───────────────

def _cfg(token=""):
    cfg = MagicMock()
    cfg.phone.token = token
    cfg.phone.host = "0.0.0.0"
    cfg.phone.port = 8765
    return cfg


def test_phonehub_chat_is_routed_to_on_chat_not_handle_message(monkeypatch):
    """Chat messages need caller-specific routing (voice vs text, brevity
    rules) — PhoneHubCore.handle_message() deliberately does not know about
    "chat" at all; the subclass must intercept it first."""
    from friday.phone import PhoneHub
    from friday_core.config import settings as core_settings

    monkeypatch.setattr(core_settings.phone, "token", "a-strong-token-123")
    hub = PhoneHub(_cfg())
    seen = []
    hub.on_chat = lambda text, voice: seen.append((text, voice)) or "ok"

    class FakeWS:
        class request:
            headers = {"Sec-WebSocket-Protocol": "friday-auth-a-strong-token-123"}

        def __init__(self):
            self._msgs = [json.dumps({"type": "chat", "text": "what time is it", "voice": True})]

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self._msgs:
                return self._msgs.pop(0)
            raise StopAsyncIteration

        async def close(self, code, reason):
            pass

        async def send(self, data):
            pass

    asyncio.run(hub._handler(FakeWS()))
    # _handle_chat spawns a background thread — give it a moment.
    for _ in range(50):
        if seen:
            break
        time.sleep(0.02)
    assert seen == [("what time is it", True)]


def test_phonehub_non_chat_messages_go_through_shared_handle_message(monkeypatch):
    from friday.phone import PhoneHub
    from friday_core.config import settings as core_settings

    monkeypatch.setattr(core_settings.phone, "token", "a-strong-token-123")
    hub = PhoneHub(_cfg())

    class FakeWS:
        class request:
            headers = {"Sec-WebSocket-Protocol": "friday-auth-a-strong-token-123"}

        def __init__(self):
            self._msgs = [json.dumps({"type": "state", "battery": 55, "current_app": "chrome"})]

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self._msgs:
                return self._msgs.pop(0)
            raise StopAsyncIteration

        async def close(self, code, reason):
            pass

    asyncio.run(hub._handler(FakeWS()))
    assert hub.state.get("battery") == 55
    assert hub.state.get("current_app") == "chrome"


# ── The id-echo contract command() actually depends on ─────────────────────

def test_command_tracks_multiple_in_flight_requests_by_id():
    """This is what the old single-shared-result design couldn't do at all —
    two commands in flight at once used to corrupt each other's result."""
    from friday_core.phone_hub import PhoneHubCore

    core = PhoneHubCore()
    core._loop = asyncio.new_event_loop()
    loop_thread = threading.Thread(target=core._loop.run_forever, daemon=True)
    loop_thread.start()
    core._connections["dev1"] = "ws-handle"

    captured_ids = []

    async def fake_send_one(ws, msg):
        captured_ids.append(msg["id"])

    core._send_one = fake_send_one

    results = {}

    def issue(name):
        results[name] = core.command({"type": "open_app", "name": name}, timeout=0.3)

    t1 = threading.Thread(target=issue, args=("spotify",))
    t2 = threading.Thread(target=issue, args=("maps",))
    t1.start(); t2.start()
    t1.join(); t2.join()
    core._loop.call_soon_threadsafe(core._loop.stop)
    loop_thread.join(timeout=2)
    core._loop.close()

    assert len(captured_ids) == 2
    assert len(set(captured_ids)) == 2, "each in-flight command must get its OWN id"
    # Both timed out (no real phone replying) but independently, not corrupting each other.
    assert results["spotify"] == "sent to your phone (no confirmation yet)."
    assert results["maps"] == "sent to your phone (no confirmation yet)."


def test_mobile_app_echoes_command_id_back(monkeypatch):
    """Pin the actual FridayService.kt fix: the id from an incoming command
    message must be echoed back in the "result" reply, or PhoneHubCore's
    per-command tracking can never match a response to its request."""
    src = (ROOT_DIR / "mobile" / "app" / "src" / "main" / "java" / "com" / "friday"
           / "companion" / "FridayService.kt").read_text(encoding="utf-8")
    assert 'o.optString("id")' in src
    assert 'reply.put("id"' in src
