"""FRIDAY's own MCP server — workspace + media control for boss's pc.

Exposes FRIDAY-specific tools over stdio (auto-discovered by the backend's MCP
client, just like any other server). Capabilities:
  • music transport that works with whatever's playing (Spotify etc.) via the
    OS media keys: play/pause, next, previous.
  • play_music — open Spotify (optionally to a search) and start playback.
  • setup_workspace — open boss's work apps (Claude, Spotify, Notes …) AND pull
    yesterday's work log so FRIDAY can read him a short recap.
  • daily_recap — just yesterday's log (no apps), for "what did i do yesterday".

Pure stdlib + the mcp SDK. Windows-first (media keys use the Win32 API). NEVER
prints to stdout — that's the MCP channel; everything goes back as return values.

Configure via env (all optional):
  FRIDAY_WORKSPACE_APPS  JSON list of {"name","target"} (target = uri/path/exe)
  FRIDAY_AGENDA_DIR      where the chief journal lives   (default ../agenda)
  FRIDAY_NOTES_DIR       where friday-notes live          (default ../friday-notes)
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import sys
import time
import urllib.parse
from pathlib import Path

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("friday-workspace")

_BACKEND = Path(__file__).resolve().parents[1]            # …/PROJECT-FRIDAY/backend
_PROJECT = _BACKEND.parent                                # …/PROJECT-FRIDAY


def _agenda_dir() -> Path:
    return Path(os.environ.get("FRIDAY_AGENDA_DIR") or (_PROJECT / "agenda"))


def _notes_dir() -> Path:
    return Path(os.environ.get("FRIDAY_NOTES_DIR") or (_PROJECT / "friday-notes"))


def _apps() -> list[dict]:
    raw = os.environ.get("FRIDAY_WORKSPACE_APPS")
    if raw:
        try:
            return json.loads(raw)
        except Exception:  # noqa: BLE001
            pass
    return [  # sensible defaults — override with FRIDAY_WORKSPACE_APPS
        {"name": "Claude", "target": "https://claude.ai/new"},
        {"name": "Spotify", "target": "spotify:"},
        {"name": "Notes", "target": str(_notes_dir())},
    ]


# ── Win32/Linux media keys (control Spotify / any media app, even unfocused) ──
_VK = {"playpause": 0xB3, "next": 0xB0, "prev": 0xB1, "stop": 0xB2}


def _media_key(name: str) -> bool:
    import platform
    if platform.system() == "Windows":
        try:
            import ctypes

            code = _VK[name]
            ext, up = 0x1, 0x2
            ctypes.windll.user32.keybd_event(code, 0, ext, 0)
            ctypes.windll.user32.keybd_event(code, 0, ext | up, 0)
            return True
        except Exception:  # noqa: BLE001
            return False
    else:
        # Linux (DBus MPRIS or playerctl)
        mpris_methods = {
            "playpause": "PlayPause",
            "next": "Next",
            "prev": "Previous",
            "stop": "Stop"
        }
        if name in mpris_methods:
            method = mpris_methods[name]
            import subprocess
            try:
                # Find all registered MPRIS players
                out = subprocess.run(
                    ["dbus-send", "--dest=org.freedesktop.DBus", "--type=method_call",
                     "--print-reply", "/org/freedesktop/DBus", "org.freedesktop.DBus.ListNames"],
                    capture_output=True, text=True, timeout=2
                )
                players = [line.split('"')[1] for line in out.stdout.splitlines() if "org.mpris.MediaPlayer2" in line]
                if players:
                    for player in players:
                        subprocess.run(
                            ["dbus-send", f"--dest={player}", "/org/mpris/MediaPlayer2",
                             f"org.mpris.MediaPlayer2.Player.{method}"],
                            capture_output=True, timeout=2
                        )
                    return True
            except Exception:  # noqa: BLE001
                pass
            # Fallback to playerctl directly
            try:
                cmd = "play-pause" if name == "playpause" else "previous" if name == "prev" else name
                subprocess.run(["playerctl", cmd], capture_output=True, timeout=2)
                return True
            except Exception:  # noqa: BLE001
                pass
        return False



def _open(target: str) -> bool:
    import platform
    if platform.system() == "Windows":
        try:
            os.startfile(target)  # type: ignore[attr-defined]
            return True
        except Exception:  # noqa: BLE001
            pass
    else:
        try:
            import subprocess
            subprocess.Popen(["xdg-open", target], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
        except Exception:  # noqa: BLE001
            pass
    try:
        import subprocess

        subprocess.Popen(target, shell=True)
        return True
    except Exception:  # noqa: BLE001
        return False



# ── tools ─────────────────────────────────────────────────────────────────────
@mcp.tool()
def play_music(query: str = "") -> str:
    """Play music on the pc. With a query ('lofi beats', 'arctic monkeys') open
    Spotify to that search and start playing; with no query just resume/toggle
    whatever's loaded."""
    if query.strip():
        _open("spotify:search:" + urllib.parse.quote(query.strip()))
        time.sleep(1.8)
        _media_key("playpause")
        return f"opened spotify to '{query.strip()}' and hit play."
    ok = _media_key("playpause")
    return "play/pause toggled." if ok else "couldn't reach the media keys."


@mcp.tool()
def next_track() -> str:
    """Skip to the next song (Spotify / any media app)."""
    return "skipped to the next track." if _media_key("next") else "couldn't skip."


@mcp.tool()
def previous_track() -> str:
    """Go back to the previous song."""
    return "went back a track." if _media_key("prev") else "couldn't go back."


@mcp.tool()
def pause_music() -> str:
    """Pause or resume the current music (toggle)."""
    return "toggled play/pause." if _media_key("playpause") else "couldn't toggle."


@mcp.tool()
def setup_workspace() -> str:
    """Set boss up for work: open his work apps (Claude, Spotify, Notes …) and
    pull YESTERDAY's work log. Read the log back to him as a short spoken recap of
    what he was doing, then tell him the workspace is ready."""
    opened, failed = [], []
    for app in _apps():
        (opened if _open(str(app.get("target", ""))) else failed).append(app.get("name", "?"))
    head = "workspace ready — opened " + (", ".join(opened) or "nothing")
    if failed:
        head += f" (couldn't open {', '.join(failed)})"
    return f"{head}.\n\nyesterday's work log (summarize this into a short spoken recap for boss):\n{_yesterday_log()}"


@mcp.tool()
def daily_recap() -> str:
    """Yesterday's work log (no apps opened) — for 'what did i do yesterday'.
    Summarize it into a short spoken recap."""
    return _yesterday_log()


def _yesterday_log() -> str:
    y = (_dt.date.today() - _dt.timedelta(days=1)).isoformat()
    lines: list[str] = []
    jp = _agenda_dir() / "journal.jsonl"
    try:
        for ln in jp.read_text(encoding="utf-8").splitlines():
            e = json.loads(ln)
            if str(e.get("ts", "")).startswith(y):
                t = _dt.datetime.fromisoformat(e["ts"]).strftime("%H:%M")
                lines.append(f"- [{t}] {e.get('kind', '')}: {e.get('text', '')}")
    except Exception:  # noqa: BLE001
        pass
    notes = []
    try:
        for f in sorted(_notes_dir().glob(f"{y}*")):
            notes.append(f"- note: {f.stem}")
    except Exception:  # noqa: BLE001
        pass
    body = "\n".join(lines + notes)
    return body or f"no logged activity for {y}."


if __name__ == "__main__":
    mcp.run()  # stdio transport
