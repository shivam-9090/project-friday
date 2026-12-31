"""FRIDAY backend SERVER — the brain.

Runs the full assistant (whisper, gpt-oss, vision, memory, MCP, phone) and serves
a GUI websocket so the frontend can connect as a SEPARATE process. Start this,
then start the frontend (or just use it headless — voice works without a GUI).

    python server.py            (or: ./run_backend.sh)
"""
from __future__ import annotations

import os
import pathlib
import queue
import sys
import tempfile
import traceback

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from friday import config
from friday.assistant import Baymax, Friday
from friday.guihub import GuiHub
from friday.singleton import acquire

EYE_PATH = os.path.join(tempfile.gettempdir(), "friday_eye.jpg")

# Written when the backend is fully ready; deleted on clean shutdown.
# run_backend.sh (and any other watcher) polls this file instead of sleeping.
READY_FILE = pathlib.Path(tempfile.gettempdir()) / "friday_ready"


class ListenRetry:
    """How long to wait before listening again. Without a working microphone every
    try fails at once, and trying again at once wrote gigabytes of the same error
    to the log. Typed messages still get through while this waits."""

    READY, SLOWEST = 0.05, 30.0

    def __init__(self):
        self.worked()

    def worked(self) -> None:
        self.wait, self._last = self.READY, None

    def failed(self, error: Exception) -> bool:
        """Slow down. True when this error is new and should be shown."""
        self.wait = min(self.SLOWEST, max(1.0, self.wait * 2))
        new = repr(error) != self._last
        self._last = repr(error)
        return new


def main(cfg_path: str | None = None):
    if not acquire():
        print("[friday] a backend is already running — only one backend at a time. "
              "(the GUI is separate; just run ./run_frontend.sh to connect to this one.)")
        sys.exit(1)

    # clear any stale ready-file from a previous crash
    READY_FILE.unlink(missing_ok=True)

    cfg = config.load(cfg_path)
    port = int(getattr(getattr(cfg, "gui", None), "port", 8766))
    hub = GuiHub(port=port)
    friday = Friday(cfg_path, on_event=hub.broadcast)
    hub.start()
    hub.broadcast("ready", "")
    hub.broadcast("eye", "off")        # clean initial state for any GUI that connects
    hub.broadcast("ambient", "1" if getattr(cfg.vision, "ambient", False) else "0")
    listening = True
    hub.broadcast("state", "listening")
    print("[server] backend ready. voice loop running; frontend can connect now.")

    # Signal to any polling watcher (run_backend.sh, tests, systemd, etc.)
    READY_FILE.touch()

    retry = ListenRetry()
    try:
        while True:
            try:
                cmd = hub.commands.get(timeout=retry.wait)
            except queue.Empty:
                if listening:
                    try:
                        friday.tick()
                        retry.worked()
                    except Exception as e:  # noqa: BLE001
                        if retry.failed(e):
                            traceback.print_exc()
                            hub.broadcast("error", str(e))
                continue

            c = cmd.get("cmd")
            if c == "text":
                try:
                    friday.handle_text(cmd.get("text", ""))
                except Exception as e:  # noqa: BLE001
                    traceback.print_exc()
                    hub.broadcast("error", str(e))
            elif c == "listen":
                listening = bool(cmd.get("on", True))
                hub.broadcast("state", "listening" if listening else "idle")
            elif c == "eye":
                src = cmd.get("source", "camera")
                if friday.vision is not None:
                    if src == "off":
                        friday.vision.stop_preview()
                        hub.broadcast("eye", "off")
                    else:
                        friday.vision.start_preview(EYE_PATH, source=src)
                        hub.broadcast("eye", src)
            elif c == "ambient":
                on = bool(cmd.get("on"))
                friday.start_ambient() if on else friday.stop_ambient()
                hub.broadcast("ambient", "1" if on else "0")
            elif c == "quit":
                break
    except KeyboardInterrupt:
        print("\n[server] stopping.")
    finally:
        friday.stop()
        READY_FILE.unlink(missing_ok=True)   # clean up so next boot starts fresh


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("doctor", "--doctor", "-d"):
        from friday.doctor import Doctor
        doc = Doctor()
        success = doc.check_all()
        sys.exit(0 if success else 1)
    main(sys.argv[1] if len(sys.argv) > 1 else None)
