"""FRIDAY desktop frontend — a thin GUI client.

The backend (server.py / run_backend.sh) holds the brains + models and serves a
GUI websocket. This frontend just CONNECTS to it: shows live events and sends
commands. No models load here. Start the backend first; this auto-reconnects.

Run:
    ./run_frontend.sh
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import tempfile
from pathlib import Path

from PySide6.QtCore import QObject, QThread, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QGuiApplication
from PySide6.QtQml import QQmlApplicationEngine

HERE = Path(__file__).resolve().parent
BACKEND = HERE.parent / "backend"
sys.path.insert(0, str(BACKEND))

EYE_PATH = os.path.join(tempfile.gettempdir(), "friday_eye.jpg")


def _api_port() -> int:
    try:
        from friday_core.config import settings
        return settings.api_port
    except Exception:
        return 8000


def _gui_port() -> int:
    """Port owned by backend/server.py's real voice/vision GUI transport."""
    try:
        from friday import config
        return int(getattr(config.load().gui, "port", 8766))
    except Exception:
        return 8766


def _api_token() -> str:
    """The local control token. Only valid over loopback, by design."""
    try:
        from friday_core.config import settings
        return settings.phone.token
    except Exception:
        return ""


class BackendClient(QThread):
    """WebSocket client to the backend server. Reconnects if the backend is down."""

    event = Signal(str, str)  # kind, data

    def __init__(self, url: str, token: str = "", quiet: bool = False):
        super().__init__()
        self.url = url
        # Sent as a WebSocket subprotocol, never as a query parameter — a token
        # in the URL is written verbatim into the server's access log.
        self.token = token
        self.quiet = quiet
        self._send_q: "queue.Queue[dict]" = queue.Queue()
        self._alive = True

    def run(self):
        import asyncio

        asyncio.run(self._loop())

    async def _loop(self):
        import asyncio

        import websockets

        while self._alive:
            try:
                subprotocols = [f"friday-auth-{self.token}"] if self.token else None
                async with websockets.connect(
                    self.url, max_size=2 ** 20, subprotocols=subprotocols
                ) as ws:
                    if not self.quiet:
                        self.event.emit("connection", "online")
                        self.event.emit("info", "connected to voice backend")
                    sender = asyncio.create_task(self._sender(ws))
                    try:
                        async for raw in ws:
                            try:
                                o = json.loads(raw)
                                kind = o.get("kind")
                                if kind:
                                    self.event.emit(str(kind), str(o.get("data", "")))
                                else:
                                    # Translate legacy-mapped message formats
                                    msg_type = o.get("type")
                                    if msg_type == "heard":
                                        self.event.emit("heard", str(o.get("text", "")))
                                    elif msg_type == "reply":
                                        self.event.emit("reply", str(o.get("text", "")))
                                    elif msg_type == "state":
                                        self.event.emit("state", str(o.get("value", "")))
                                    elif msg_type == "ready":
                                        self.event.emit("ready", "")
                                    elif msg_type == "error":
                                        self.event.emit("error", str(o.get("text", "")))
                                    elif msg_type == "device_status":
                                        # A real phone (mobile/IMPLEMENTATION_TRACKER.md's
                                        # companion app) connecting/disconnecting over the
                                        # same /ws this HUD is on — never this HUD's own
                                        # loopback connection, the server already excludes
                                        # that. See apps/api/main.py's _mobile_device_status.
                                        self.event.emit("device_status", json.dumps({
                                            "connected": bool(o.get("connected")),
                                            "count": int(o.get("device_count", 0)),
                                        }))
                            except Exception:  # noqa: BLE001
                                pass
                    finally:
                        sender.cancel()
                if not self.quiet:
                    self.event.emit("connection", "offline")
                await asyncio.sleep(1)
            except Exception as e:  # noqa: BLE001 — backend not up yet; wait + retry
                import traceback
                traceback.print_exc()
                if not self.quiet:
                    self.event.emit("connection", "offline")
                    self.event.emit("state", "loading")
                    self.event.emit("info", f"voice backend offline - start run_backend.sh ({e})")
                await asyncio.sleep(2)

    async def _sender(self, ws):
        import asyncio

        while self._alive:
            try:
                msg = self._send_q.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.05)
                continue
            try:
                await ws.send(json.dumps(msg))
            except Exception:  # noqa: BLE001
                return

    def send(self, msg: dict):
        self._send_q.put(msg)

    def stop(self):
        self._alive = False


class VirtualTerminal:
    def __init__(self, cols=80, rows=24):
        self.cols = cols
        self.rows = rows
        self.grid = [[" " for _ in range(cols)] for _ in range(rows)]
        self.cursor_x = 0
        self.cursor_y = 0
        self.escape_buffer = ""
        self.in_escape = False

    def clear(self):
        self.grid = [[" " for _ in range(self.cols)] for _ in range(self.rows)]
        self.cursor_x = 0
        self.cursor_y = 0

    def feed(self, char: str):
        if self.in_escape:
            self.escape_buffer += char
            if char.isalpha() or char in ("H", "J", "K", "m"):
                self.in_escape = False
                self._handle_escape(self.escape_buffer)
                self.escape_buffer = ""
            return

        if char == "\x1b":
            self.in_escape = True
            self.escape_buffer = char
            return

        if char == "\n":
            self.cursor_y = min(self.rows - 1, self.cursor_y + 1)
            self.cursor_x = 0
            return
        if char == "\r":
            self.cursor_x = 0
            return

        if 0 <= self.cursor_x < self.cols and 0 <= self.cursor_y < self.rows:
            self.grid[self.cursor_y][self.cursor_x] = char
        self.cursor_x = min(self.cols - 1, self.cursor_x + 1)

    def _handle_escape(self, seq: str):
        if not seq.startswith("\x1b["):
            return
        body = seq[2:]
        if not body:
            return
        cmd = body[-1]
        params_str = body[:-1]
        
        params = []
        if params_str:
            try:
                params = [int(p) for p in params_str.split(";")]
            except ValueError:
                pass

        if cmd == "H" or cmd == "f":
            y = params[0] - 1 if len(params) > 0 else 0
            x = params[1] - 1 if len(params) > 1 else 0
            self.cursor_y = max(0, min(self.rows - 1, y))
            self.cursor_x = max(0, min(self.cols - 1, x))
        elif cmd == "J":
            val = params[0] if params else 0
            if val == 2:
                self.clear()
        elif cmd == "K":
            val = params[0] if params else 0
            if val == 0 or val == 2:
                if 0 <= self.cursor_y < self.rows:
                    for x in range(self.cursor_x, self.cols):
                        self.grid[self.cursor_y][x] = " "
        elif cmd == "B":
            val = params[0] if params else 1
            self.cursor_y = min(self.rows - 1, self.cursor_y + val)
        elif cmd == "D":
            val = params[0] if params else 1
            self.cursor_x = max(0, self.cursor_x - val)

    def get_text(self) -> str:
        return "\n".join("".join(row).rstrip() for row in self.grid)


class Bridge(QObject):
    """Exposed to QML as `bridge`. Same interface as before — QML is unchanged."""

    event = Signal(str, str, arguments=["kind", "data"])
    stats = Signal(str, arguments=["text"])
    metrics = Signal(
        float, float, float, float, float, float,
        arguments=["cpu", "ram", "gpu", "vramUsed", "vramTotal", "temp"],
    )
    globeUpdated = Signal(str, arguments=["text"])

    def __init__(self, url: str, status_url: str | None = None, status_token: str = ""):
        super().__init__()
        # Commands and conversation state belong to backend/server.py's GuiHub.
        self._client = BackendClient(url)
        self._client.event.connect(self.event)
        # The API owns paired-device presence. Keep this read-only connection
        # separate so API messages can never masquerade as voice-runtime state.
        self._status_client = (
            BackendClient(status_url, token=status_token, quiet=True)
            if status_url and status_token else None
        )
        if self._status_client is not None:
            self._status_client.event.connect(self._forward_status_event)
        self._timer = QTimer(self)
        self._timer.setInterval(2000)
        self._timer.timeout.connect(self._poll_stats)
        self._globe_alive = False
        self._globe_thread = None
        self._globe_proc = None

    def start(self):
        self._client.start()
        if self._status_client is not None:
            self._status_client.start()
        self._timer.start()
        self._poll_stats()
        
        globe_bin = self._globe_bin()
        if globe_bin:
            self._globe_alive = True
            import threading
            self._globe_thread = threading.Thread(target=self._run_globe, args=(globe_bin,), daemon=True)
            self._globe_thread.start()

    @staticmethod
    def _globe_bin() -> str | None:
        """The optional `globe` terminal program (cargo install globe-cli)."""
        import shutil
        local = Path.home() / ".cargo" / "bin" / "globe"
        return str(local) if local.exists() else shutil.which("globe")

    @Slot(result=bool)
    def hasGlobe(self) -> bool:
        return self._globe_bin() is not None

    def _run_globe(self, globe_bin: str):
        import os
        import pty
        import fcntl
        import termios
        import struct
        import select
        import time
        import textwrap

        master_fd = None
        try:
            # Create a pseudo-terminal (PTY) pair
            master_fd, slave_fd = pty.openpty()

            # Set window size of the slave PTY to 48x24 (rows, cols)
            # struct.pack('HHHH', rows, cols, x_pixels, y_pixels)
            win_size = struct.pack("HHHH", 24, 48, 0, 0)
            fcntl.ioctl(slave_fd, termios.TIOCSWINSZ, win_size)

            # Start subprocess with stdout and stdin connected to the slave PTY
            self._globe_proc = subprocess.Popen(
                [globe_bin, "-s", "-n", "-c", "2", "-g", "10", "-r", "15"],
                stdin=slave_fd,
                stdout=slave_fd,
                stderr=subprocess.DEVNULL,
                close_fds=True,
                text=False
            )
            
            # Close the slave descriptor in the parent process to avoid leaks
            os.close(slave_fd)

            vt = VirtualTerminal(cols=48, rows=24)
            while self._globe_alive:
                # Wait for data with a timeout
                r, _, _ = select.select([master_fd], [], [], 0.05)
                if r:
                    try:
                        data = os.read(master_fd, 4096)
                        if not data:
                            break
                        data_str = data.decode("utf-8", errors="ignore")
                        for char in data_str:
                            vt.feed(char)
                        
                        # Clean up empty lines and strip common leading whitespace
                        lines = vt.get_text().splitlines()
                        while lines and not lines[0].strip():
                            lines.pop(0)
                        while lines and not lines[-1].strip():
                            lines.pop()
                        final_text = textwrap.dedent("\n".join(lines))
                        self.globeUpdated.emit(final_text)
                    except OSError:
                        break
                else:
                    time.sleep(0.01)
        except Exception as e:
            print(f"Globe error: {e}")
        finally:
            if master_fd is not None:
                try:
                    os.close(master_fd)
                except Exception:
                    pass

    @Slot(str, str)
    def _forward_status_event(self, kind: str, data: str):
        if kind == "device_status":
            self.event.emit(kind, data)

    @Slot(str)
    def sendText(self, text: str):
        text = text.strip()
        if text:
            self._client.send({"cmd": "text", "text": text})

    @Slot(bool)
    def setListening(self, on: bool):
        self._client.send({"cmd": "listen", "on": bool(on)})

    @Slot(str)
    def setEye(self, source: str):
        self._client.send({"cmd": "eye", "source": source})

    @Slot(bool)
    def setAmbient(self, on: bool):
        self._client.send({"cmd": "ambient", "on": bool(on)})

    @Slot(result=str)
    def setup(self) -> str:
        """What this computer really runs, as JSON for the labels on screen."""
        info = {"gpu": "none", "brain": "?", "voice": "?", "eyes": "off"}
        try:
            name = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=2,
            ).stdout.strip().splitlines()[0]
            info["gpu"] = name.replace("NVIDIA ", "").replace("GeForce ", "")
        except Exception:  # noqa: BLE001 - no NVIDIA card, the panel says so
            pass
        try:
            from friday import config
            cfg = config.load()
            info["brain"] = cfg.llm.model
            info["voice"] = f"{cfg.stt.engine.replace('faster-', '')} + {cfg.tts.engine}"
            info["eyes"] = cfg.vision.model if cfg.vision.enabled else "off"
        except Exception as e:  # noqa: BLE001
            print(f"[gui] could not read the settings: {e}")
        return json.dumps(info)

    @Slot(result=str)
    def eyeUrl(self) -> str:
        return Path(EYE_PATH).as_uri()

    @Slot()
    def shutdown(self):
        self._globe_alive = False
        if self._globe_proc:
            try:
                self._globe_proc.terminate()
            except Exception:
                pass
        self._client.stop()
        self._client.wait(1500)
        if self._status_client is not None:
            self._status_client.stop()
            self._status_client.wait(1500)

    # ── system monitor (local — frontend runs on the same PC) ──────────────
    def _poll_stats(self):
        import psutil

        cpu = float(psutil.cpu_percent())
        ram = float(psutil.virtual_memory().percent)
        util, used, total, temp = self._gpu_numbers()
        self.metrics.emit(cpu, ram, util, used, total, temp)
        vram = f"vram {used / 1024:.1f}/{total / 1024:.0f}gb" if total else "vram n/a"
        self.stats.emit(f"cpu {cpu:.0f}%   ram {ram:.0f}%   gpu {util:.0f}%   {vram}   {temp:.0f}c")

    @staticmethod
    def _gpu_numbers():
        try:
            out = subprocess.run(
                ["nvidia-smi",
                 "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=2,
            ).stdout.strip()
            util, used, total, temp = [float(x.strip()) for x in out.split(",")]
            return util, used, total, temp
        except Exception:  # noqa: BLE001
            return 0.0, 0.0, 0.0, 0.0


def main():
    from PySide6.QtQuickControls2 import QQuickStyle

    QQuickStyle.setStyle("Basic")
    app = QGuiApplication(sys.argv)
    app.setApplicationName("FRIDAY")
    app.setDesktopFileName("project-friday")   # shows the right name and icon in the dock

    gui_port = _gui_port()
    api_port = _api_port()
    token = _api_token()
    bridge = Bridge(
        f"ws://127.0.0.1:{gui_port}",
        status_url=f"ws://127.0.0.1:{api_port}/ws",
        status_token=token,
    )
    engine = QQmlApplicationEngine()
    engine.rootContext().setContextProperty("bridge", bridge)
    engine.load(QUrl.fromLocalFile(str(HERE / "qml" / "Main.qml")))
    if not engine.rootObjects():
        sys.exit("failed to load qml")

    bridge.start()
    app.aboutToQuit.connect(bridge.shutdown)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
