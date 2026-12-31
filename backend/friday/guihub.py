"""GUI WebSocket hub — lets the frontend run as a SEPARATE process.

The backend (server.py) holds the brains + models. The frontend connects here as
a thin client: it receives live events (state / heard / reply / eye / ambient)
and sends commands (text / listen / eye / ambient). This is what makes backend
and frontend independent — start the backend once, connect/restart the GUI freely.
"""
from __future__ import annotations

import asyncio
import json
import queue
import threading


class GuiHub:
    def __init__(self, host: str = "127.0.0.1", port: int = 8766):
        self.host = host
        self.port = port
        self.clients: set = set()
        self.commands: "queue.Queue[dict]" = queue.Queue()
        self.last: dict = {}     # last state/ready/eye/ambient -> snapshot new clients
        self._loop = None

    def start(self):
        threading.Thread(target=self._serve, name="gui-hub", daemon=True).start()
        print(f"[gui] hub listening on ws://{self.host}:{self.port}  (frontend connects here)")

    def _serve(self):
        import websockets

        async def main():
            async with websockets.serve(self._handler, self.host, self.port, max_size=2 ** 20):
                self._loop = asyncio.get_running_loop()
                await asyncio.Future()

        try:
            asyncio.run(main())
        except Exception as e:  # noqa: BLE001
            print(f"[gui] server error: {e}")

    async def _handler(self, ws):
        self.clients.add(ws)
        try:  # snapshot so a freshly-opened GUI shows current state immediately
            for kind, data in list(self.last.items()):
                await ws.send(json.dumps({"kind": kind, "data": data}))
            async for raw in ws:
                try:
                    self.commands.put(json.loads(raw))
                except Exception:  # noqa: BLE001
                    pass
        except Exception:  # noqa: BLE001
            pass
        finally:
            self.clients.discard(ws)

    # called from Friday's on_event (any thread) ─────────────────────────────
    def broadcast(self, kind: str, data) -> None:
        data = str(data)
        if kind in ("state", "ready", "eye", "ambient", "reply"):
            self.last[kind] = data
        if self._loop is None:
            return
        try:
            asyncio.run_coroutine_threadsafe(self._send_all(kind, data), self._loop)
        except Exception:  # noqa: BLE001
            pass

    async def _send_all(self, kind: str, data: str):
        msg = json.dumps({"kind": kind, "data": data})
        for ws in list(self.clients):
            try:
                await ws.send(msg)
            except Exception:  # noqa: BLE001
                self.clients.discard(ws)
