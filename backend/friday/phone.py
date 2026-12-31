"""Phone bridge — FRIDAY's link to your Android phone (mobile-setup.md).

The Friday Companion app (mobile/) opens a WebSocket to this hub and streams
phone context — battery, current app, screen state, location, notifications —
and receives commands back (e.g. notify / speak).

Uses the `websockets` library directly (no uvicorn) for a small, reliable
server, since this process (the desktop voice loop) isn't an ASGI app the way
apps/api/main.py is — see infra/systemd/README.md for why two hub processes
exist at all. All the actual state/notification/command-tracking logic lives
in friday_core.phone_hub.PhoneHubCore, shared with the API server's
FastAPIPhoneHub, so the two don't drift into two different implementations
of the same thing again (that's exactly how this hub kept an insecure
query-string-token auth path alive for months after the other one was fixed).
This class only adds the parts that genuinely differ: the raw `websockets`
server loop, subprotocol-based auth, and remote-chat routing.
"""
from __future__ import annotations

import asyncio
import json
import threading

from friday_core.phone_hub import PhoneHubCore
from friday_core.security import is_weak_secret


class PhoneHub(PhoneHubCore):
    def __init__(self, cfg, on_event=None, chief=None, on_notification=None):
        super().__init__(chief=chief, on_notification=on_notification)
        p = cfg.phone
        self.host = str(getattr(p, "host", "0.0.0.0"))
        self.port = int(getattr(p, "port", 8765))

        # config.yaml intentionally ships phone.token blank — it's committed
        # to git, so the shared secret must come from the environment
        # (PHONE_HUB_TOKEN in .env), never hardcoded here. friday.config.load()
        # is a plain YAML loader with no env-var awareness of its own, so that
        # fallback has to happen here explicitly, or a blank config.yaml value
        # silently means self.token = None -> the auth check below is skipped
        # entirely and the hub accepts any connection. (This is exactly the
        # regression that shipped once already — see tests/test_audit_fixes.py.)
        tok = getattr(p, "token", None)
        if tok in (None, "null", ""):
            try:
                from friday_core.config import settings as _core_settings
                tok = _core_settings.phone.token
            except Exception:  # noqa: BLE001
                tok = None
        self.token = None if tok in (None, "null", "") else str(tok)
        self._weak_token = bool(self.token) and is_weak_secret(self.token)
        if not self.token:
            print("[phone] WARNING: no PHONE_HUB_TOKEN set — the phone hub is refusing "
                  "ALL connections until one is configured. Run ./scripts/rotate-secrets.sh "
                  "and set PHONE_HUB_TOKEN in .env.")
        elif self._weak_token:
            print(f"[phone] WARNING: PHONE_HUB_TOKEN is still the shipped default "
                  f"'{self.token}' — refusing connections until it's rotated. "
                  f"Run ./scripts/rotate-secrets.sh.")

        self._on_event = on_event or (lambda k, d: None)
        self.on_chat = None    # set by the assistant: (text, voice) -> spoken reply
        self._ws = None        # the single connected device (this hub serves one phone)
        self._stop = False

    # ── server lifecycle ────────────────────────────────────────────────────
    def start(self):
        threading.Thread(target=self._serve, name="phone-hub", daemon=True).start()
        print(f"[phone] hub listening on ws://{self.host}:{self.port}  (token={'set' if self.token else 'none'})")

    def _serve(self):
        from http import HTTPStatus

        import websockets

        def process_request(connection, request):
            # a plain browser hitting the URL sends Connection: keep-alive (not a
            # websocket upgrade) — answer with a friendly page instead of spamming
            # InvalidUpgrade tracebacks. real WS clients (the app) pass through.
            if request.headers.get("Upgrade", "").lower() != "websocket":
                return connection.respond(
                    HTTPStatus.OK,
                    "FRIDAY phone hub is running. open the companion app and connect.\n",
                )
            return None

        async def main():
            async with websockets.serve(
                self._handler, self.host, self.port, max_size=2 ** 20,
                process_request=process_request,
            ):
                self._loop = asyncio.get_running_loop()
                await asyncio.Future()  # run until the process exits

        try:
            asyncio.run(main())
        except OSError as e:  # noqa: BLE001
            if getattr(e, "errno", None) in (48, 98, 10048):
                print(f"[phone] port {self.port} is already in use — another FRIDAY "
                      "instance is probably running. close the other window and use "
                      "just one (frontend OR headless, not both).")
            else:
                print(f"[phone] server error: {e}")
        except Exception as e:  # noqa: BLE001
            print(f"[phone] server error: {e}")

    async def _handler(self, websocket):
        # Token travels as a WebSocket subprotocol ("friday-auth-<token>"),
        # never in the query string — a query-string token gets written
        # straight into any reverse proxy / router log in between. Matches the
        # convention used by the API control plane's /ws endpoint.
        try:
            protocols = websocket.request.headers.get("Sec-WebSocket-Protocol", "")
        except Exception:  # noqa: BLE001
            protocols = ""
        token = None
        for p in protocols.split(","):
            p = p.strip()
            if p.startswith("friday-auth-"):
                token = p[len("friday-auth-"):]
                break

        if not self.token or self._weak_token:
            # No configured token, or a known-public shipped default: refuse
            # everyone rather than silently accept every connection.
            await websocket.close(1008, "phone hub has no valid token configured")
            return
        if token != self.token:
            await websocket.close(1008, "bad or missing token")
            return

        device_id = "phone"   # this hub serves exactly one companion device
        self._ws = websocket
        self.register(device_id, websocket)
        self._emit("phone", "connected")
        try:
            async for raw in websocket:
                try:
                    data = json.loads(raw)
                except Exception:  # noqa: BLE001
                    continue
                kind = data.get("type", "state")
                if kind == "chat":
                    self._handle_chat(str(data.get("text", "")), bool(data.get("voice", False)))
                else:
                    self.handle_message(device_id, data)
                    if kind not in ("result", "mode", "notification"):
                        self._emit("phone_state", self.status_text())
        except Exception:  # noqa: BLE001
            pass
        finally:
            self.unregister(device_id)
            self._ws = None
            self._emit("phone", "disconnected")

    def stop(self):
        self._stop = True

    def _emit(self, kind, data):
        try:
            self._on_event(kind, data)
        except Exception:  # noqa: BLE001
            pass

    # ── chat from the app (full remote control: she runs the brain + tools) ──
    def _handle_chat(self, text: str, voice: bool = False):
        text = (text or "").strip()
        if not text or self.on_chat is None:
            return

        def work():
            self.send_to_all({"type": "state", "value": "thinking"})
            try:
                reply = self.on_chat(text, voice)   # runs the brain (+ any tools)
            except Exception as e:  # noqa: BLE001
                reply = f"sorry boss, that hit an error: {e}"
            # speak on the phone if it was a voice turn or conversational mode is on
            self.send_to_all({"type": "reply", "text": reply or "done.",
                              "speak": bool(voice or self.conversational)})
            self.send_to_all({"type": "state", "value": "idle"})

        threading.Thread(target=work, name="phone-chat", daemon=True).start()

    # ── low-level send (transport-specific) ─────────────────────────────────
    async def _send_one(self, websocket, msg: dict) -> None:
        await websocket.send(json.dumps(msg))
