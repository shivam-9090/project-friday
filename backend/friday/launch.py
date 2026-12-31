"""Launching external things, and actually CHECKING whether it worked.

Shared by tools.py and youtube.py so there is exactly one implementation of
"did that really open?".

Why this exists: `subprocess.Popen` only raises when the binary itself can't
be exec'd, and `webbrowser.open()` reports failure through a RETURN VALUE
rather than an exception. Both were being treated as "it worked" — so a
launcher that started and then failed (`xdg-open <nonexistent>` exits 4) was
reported as a success. Those strings are fed back to the model as tool
results, so FRIDAY was told the action succeeded and told the user the same
while nothing had actually opened.
"""
from __future__ import annotations

import subprocess
import tempfile
import time
import webbrowser

# How long to watch a freshly-spawned launcher before deciding it worked.
# A launcher that is going to fail does so almost immediately (xdg-open on a
# bad target exits ~0.3s with code 4); a real app is still running when the
# window closes, which is exactly the signal we want.
#
# This sits ON THE CRITICAL PATH of a spoken turn — "start a song" waits here
# before she can reply — so it is kept just wide enough to catch a fast
# failure. Measured failures land ~0.3s; 0.8s leaves margin without making
# every successful launch feel sluggish. Success exits early anyway (the poll
# breaks the moment the process exits 0); only a still-running GUI app waits
# the full window.
LAUNCH_GRACE_SECONDS = 0.8


def launch_and_verify(cmd, shell: bool = False,
                      grace: float = LAUNCH_GRACE_SECONDS) -> tuple[bool, str]:
    """Spawn a launcher and confirm it didn't fail. Returns (ok, detail).

    Still running after the grace window counts as success — that's a GUI app
    that stayed up, the normal good case.

    stderr goes to a temp FILE, not a PIPE: a pipe nobody drains fills its
    64KB buffer and would hang a chatty long-running app forever.
    """
    try:
        err_file = tempfile.TemporaryFile()
    except Exception:  # noqa: BLE001
        err_file = None
    try:
        proc = subprocess.Popen(
            cmd, shell=shell, stdout=subprocess.DEVNULL,
            stderr=err_file or subprocess.DEVNULL, start_new_session=True)
    except Exception as e:  # noqa: BLE001
        if err_file:
            err_file.close()
        return False, str(e)

    deadline = time.monotonic() + grace
    code = None
    while time.monotonic() < deadline:
        code = proc.poll()
        if code is not None:
            break
        time.sleep(0.05)

    if code is None or code == 0:
        if err_file:
            err_file.close()          # still running, or exited cleanly
        return True, ""

    detail = ""
    if err_file:
        try:
            err_file.seek(0)
            text = err_file.read().decode("utf-8", "replace").strip()
            if text:
                detail = text.splitlines()[-1][:200]
        except Exception:  # noqa: BLE001
            pass
        finally:
            err_file.close()
    return False, detail or f"exit code {code}"


def open_in_browser(url: str) -> tuple[bool, str]:
    """Open `url`, falling back to xdg-open, and report honestly.

    `webbrowser.open()` returns a BOOL saying whether it found a browser to
    hand the URL to; discarding it meant "no browser available" still read as
    a successful open.
    """
    try:
        if webbrowser.open(url):
            return True, ""
    except Exception:  # noqa: BLE001
        pass
    return launch_and_verify(["xdg-open", url])
