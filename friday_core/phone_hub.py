"""friday_core/phone_hub.py

PhoneHubCore — the ONE implementation of phone-hub state, notification
handling, and command/result routing, shared by both places FRIDAY talks to
the companion app:

    * FastAPIPhoneHub  — this process, integrated into apps/api/main.py's
      /ws endpoint (ASGI, Starlette WebSocket objects).
    * backend/friday/phone.PhoneHub — the desktop voice loop's OWN standalone
      server (raw `websockets`, no ASGI), started by Baymax.__init__.

These two exist because friday-voice.service and friday-api.service are two
separate OS processes (see infra/systemd/README.md) — a phone can only
connect to whichever one is actually running, and merging them into one
process is a bigger deployment change than this split warrants. But there is
no reason for them to have TWO INDEPENDENT IMPLEMENTATIONS of "what to do with
phone state, notifications, and command replies" — that's exactly the kind of
divergence that let the old standalone PhoneHub keep a query-string token
auth path for months after the ASGI one was hardened. Now there is one
implementation of everything except the raw send-a-frame primitive, which
genuinely differs between an ASGI WebSocket (`.send_json()`) and the
`websockets` library's raw socket (`.send(str)`).
"""
from __future__ import annotations

import asyncio
import datetime as _dt
import json
import logging
import threading
import uuid
from collections import deque
from typing import Any, Callable

logger = logging.getLogger("friday.phone_hub")


class PhoneHubCore:
    """Transport-agnostic phone hub logic.

    Subclasses provide the actual byte-sending: override `_send_one(ws, msg)`
    to deliver one JSON-shaped dict to one connected client over whatever
    transport they use.
    """

    def __init__(self, chief=None, on_notification: Callable[[dict], None] | None = None):
        self.chief = chief
        # Proactive hook: only the desktop process can actually SPEAK a
        # notification (it owns the audio devices), so this is opt-in and
        # unused by the API-server ASGI hub.
        self._on_notification = on_notification or (lambda item: None)

        self.state: dict = {}
        self.notifications: deque = deque(maxlen=80)
        self.conversational = False

        self._connections: dict[str, Any] = {}
        self._loop: asyncio.AbstractEventLoop | None = None

        # Synchronous command -> response tracking: cmd_id -> (Event, [result])
        self._pending_commands: dict[str, tuple[threading.Event, list[str]]] = {}

    @property
    def connected(self) -> bool:
        return bool(self._connections)

    # ── Connection lifecycle ────────────────────────────────────────────────

    def register(self, device_id: str, websocket: Any) -> None:
        self._connections[device_id] = websocket
        if self._loop is None:
            try:
                self._loop = asyncio.get_running_loop()
            except RuntimeError:
                self._loop = None
        logger.info(f"[phone_hub] Registered device: {device_id}")

    def unregister(self, device_id: str) -> None:
        self._connections.pop(device_id, None)
        logger.info(f"[phone_hub] Unregistered device: {device_id}")

    def connected_device_ids(self) -> list[str]:
        """IDs currently registered over /ws — includes the desktop HUD's
        own loopback connection (the all-zero dummy device id) alongside
        any real paired phones. Callers that want "is a phone connected"
        rather than "is anything connected at all" must filter that id
        out themselves; this class has no opinion on which ids are real."""
        return list(self._connections.keys())

    # ── Incoming message router ─────────────────────────────────────────────

    def handle_message(self, device_id: str, data: dict) -> None:
        """Process one incoming JSON message from the companion app.

        Chat/voice messages ("chat"/"text_command"/"text") are NOT handled
        here — they need caller-specific routing (the desktop assistant needs
        the phone_voice/phone source distinction and its own brevity rules;
        the API server routes straight through the orchestrator). Callers
        check for those message types themselves before falling back to this.
        """
        kind = data.get("type", "state")

        if kind == "result":
            cmd_id = data.get("id")
            text = data.get("text", "done.")
            if cmd_id and cmd_id in self._pending_commands:
                evt, result_container = self._pending_commands[cmd_id]
                result_container.append(str(text))
                evt.set()

        elif kind == "mode":
            self.conversational = bool(data.get("conversational", False))
            logger.info(f"[phone_hub] conversational mode: {self.conversational}")

        elif kind == "notification":
            self._add_notification(data)

        else:  # a state snapshot, may also carry a 'notifications' batch
            for k in ("battery", "charging", "current_app", "screen_on", "location"):
                if k in data:
                    self.state[k] = data[k]
            self.state["updated"] = _dt.datetime.now().strftime("%H:%M:%S")
            for n in data.get("notifications", []) or []:
                self._add_notification(n)

    def _add_notification(self, n: dict) -> None:
        item = {
            "app": str(n.get("app", "")),
            "pkg": str(n.get("pkg", "")),
            "title": str(n.get("title", "")),
            "text": str(n.get("text", "")),
            "ts": _dt.datetime.now().strftime("%H:%M"),
        }
        self.notifications.appendleft(item)
        if self.chief is not None:
            try:
                self.chief.log("phone", f"notification {item['app']}: {item['title']} {item['text']}"[:160])
            except Exception:  # noqa: BLE001
                pass
        try:
            self._on_notification(item)
        except Exception:  # noqa: BLE001
            pass

    # ── Outgoing actions (tool-facing, synchronous) ─────────────────────────

    def notify(self, text: str) -> str:
        return "sent to your phone." if self.send_to_all({"type": "notify", "text": text}) else "phone not connected."

    def say(self, text: str) -> bool:
        return self.send_to_all({"type": "say", "text": str(text)})

    def push_event(self, kind: str, data: str) -> None:
        """Mirror BAYMAX's live conversation/state to the app (voice turns too)."""
        if not self.connected:
            return
        if kind in ("heard", "reply"):
            self.send_to_all({"type": kind, "text": str(data)})
        elif kind == "state":
            self.send_to_all({"type": "state", "value": str(data)})

    def command(self, cmd: dict, timeout: float = 10.0) -> str:
        """Send an action to the phone and block for its result (open app, call…)."""
        if not self.connected:
            return "phone not connected — open the companion app and connect."

        cmd_id = str(uuid.uuid4())
        cmd = dict(cmd, id=cmd_id)
        evt = threading.Event()
        result_container: list[str] = []
        self._pending_commands[cmd_id] = (evt, result_container)
        try:
            if not self.send_to_all(cmd):
                return "phone not connected."
            if evt.wait(timeout):
                return result_container[0] if result_container else "done."
            return "sent to your phone (no confirmation yet)."
        finally:
            self._pending_commands.pop(cmd_id, None)

    # ── Status / read helpers ────────────────────────────────────────────────

    def status_text(self) -> str:
        s = self.state
        if not self.connected and not s:
            return "phone not connected. open the friday companion app and tap connect."
        bat = s.get("battery", "?")
        chg = " (charging)" if s.get("charging") else ""
        loc = f", location {s.get('location')}" if s.get("location") else ""
        return (f"battery {bat}%{chg}, current app {s.get('current_app', '?')}, "
                f"screen {'on' if s.get('screen_on') else 'off'}{loc}")

    def notifications_text(self, n: int = 8) -> str:
        if not self.notifications:
            return "no recent phone notifications."
        return "\n".join(
            f"- [{x['ts']}] {x['app']}: {x['title']} — {x['text']}"[:140]
            for x in list(self.notifications)[:n]
        )

    # ── Low-level send (transport-specific — override in a subclass) ───────

    def _send_one(self, websocket: Any, msg: dict) -> None:
        """Deliver one message to one connected client. Subclass must override."""
        raise NotImplementedError

    def send_to_all(self, msg: dict) -> bool:
        if not self.connected or self._loop is None:
            return False
        success = False
        for device_id, ws in list(self._connections.items()):
            try:
                asyncio.run_coroutine_threadsafe(self._send_one(ws, msg), self._loop)
                success = True
            except Exception as e:  # noqa: BLE001
                logger.warning(f"[phone_hub] Send to {device_id} failed: {e}")
        return success


class FastAPIPhoneHub(PhoneHubCore):
    """ASGI-integrated hub: used by apps/api/main.py's /ws endpoint."""

    async def _send_one(self, websocket, msg: dict) -> None:
        await websocket.send_json(msg)

    # Kept for compatibility with existing call sites that named this directly.
    def send_to_all(self, msg: dict) -> bool:
        return super().send_to_all(msg)
