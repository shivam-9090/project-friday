"""Single-instance guard.

Running two FRIDAYs at once is the #1 cause of VRAM blowup: each process loads
its OWN whisper model onto the GPU (~3GB each) and they fight over port 8765.
This binds a dedicated lock port; if it's already taken, a FRIDAY is running.
"""
from __future__ import annotations

import socket

_LOCK_PORT = 8799  # separate from the phone hub (8765), just a presence lock
_lock_sock: socket.socket | None = None


def acquire(port: int = _LOCK_PORT) -> bool:
    """True if we got the lock (no other FRIDAY running); False if one already is."""
    global _lock_sock
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", port))
        s.listen(1)
        _lock_sock = s  # keep the reference alive for the whole process
        return True
    except OSError:
        s.close()
        return False
