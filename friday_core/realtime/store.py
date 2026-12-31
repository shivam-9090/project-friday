"""Session lifecycle — one conversation that outlives the process.

P1.1.2 of plan.exucation.md, implementing `first.talk.md` §15.

Two properties, and the second is the interesting one.

**One session per conversation, not per utterance.** The current loop builds
its state fresh for every turn. `first.talk.md` §15 is blunt about where that
leads: desktop FRIDAY, phone FRIDAY and LiveKit FRIDAY quietly become three
slightly different people. A session here survives hundreds of audio chunks
and many turns; a restart resumes the same `conversation_id`.

**Restoring a session puts the live tracks back at REST, deliberately.**

    input=silence  brain=idle  output=silent  tools=idle

This is not laziness. The audio buffer, the in-flight generation and the
playback stream did not survive the process — restoring `output=speaking`
would assert that FRIDAY is currently talking when no sound can possibly be
coming out. This codebase has been bitten repeatedly by exactly that shape of
claim: "brain resident in vram" for a model half on the CPU, a tool reporting
success it never verified, a turn marked spoken with nothing delivered. The
tracks describe what is happening RIGHT NOW, so after a restart the only
honest value is "nothing".

What DOES survive is everything that is genuinely durable: the conversation
identity, the rolling context summary, the last committed turn, and the
handles of detached mission tools that are still running elsewhere.

Redis is the backend for the same reason the span sink uses it — both
processes already hold a connection, and it outlives a backend restart, which
is precisely the failure the acceptance criterion names. An in-memory
fallback keeps single-process and test setups working.
"""
from __future__ import annotations

import json
import threading
import time
from typing import Any

from friday_core.realtime.session import (
    BrainState,
    ConversationSession,
    InputState,
    OutputState,
    ToolState,
)

SESSION_KEY_PREFIX = "friday:realtime:session:"
DEVICE_KEY_PREFIX = "friday:realtime:device:"

#: How long an idle session stays resumable. A conversation you walk away from
#: for an afternoon should not silently continue as though no time passed —
#: "continue" then means something different to the user than to FRIDAY.
DEFAULT_TTL_SECONDS = 12 * 60 * 60

_AUTO = object()


def _redis():
    """Shared Redis, or None. Never raises, and never auto-connects under
    pytest — test sessions leaking into the live store is a mistake this
    project has already made twice with a shared Redis."""
    import os

    if os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    try:
        import redis

        from friday_core.config import settings

        return redis.from_url(settings.redis.url, decode_responses=True,
                              socket_connect_timeout=2, socket_timeout=2)
    except Exception:  # noqa: BLE001
        return None


# ── serialisation ───────────────────────────────────────────────────────────

def to_payload(session: ConversationSession) -> dict[str, Any]:
    """The DURABLE half of a session. The four live tracks are deliberately
    absent — see the module docstring."""
    return {
        "conversation_id": session.conversation_id,
        "device_id": session.device_id,
        "voice_session_id": session.voice_session_id,
        "context_summary": session.context_summary,
        "committed_turn": session.committed_turn,
        "running_tools": session.running_tools,
        "transcript": session.transcript,
        "previous_sessions": session.previous_sessions,
        "created_at": session.created_at,
        "last_activity": session.last_activity,
    }


def from_payload(payload: dict[str, Any]) -> ConversationSession | None:
    """Rebuild a session at rest. Returns None for anything unusable rather
    than inventing a conversation id."""
    if not isinstance(payload, dict) or not payload.get("conversation_id"):
        return None
    session = ConversationSession(
        conversation_id=str(payload["conversation_id"]),
        device_id=payload.get("device_id"),
        voice_session_id=payload.get("voice_session_id"),
        context_summary=payload.get("context_summary") or "",
        committed_turn=payload.get("committed_turn"),
        running_tools=dict(payload.get("running_tools") or {}),
        transcript=list(payload.get("transcript") or []),
        previous_sessions=list(payload.get("previous_sessions") or []),
        created_at=float(payload.get("created_at") or time.time()),
        last_activity=float(payload.get("last_activity") or time.time()),
    )
    # Explicitly at rest. Anything else would claim something is happening
    # that demonstrably is not.
    session.input = InputState.SILENCE
    session.brain = BrainState.IDLE
    session.output = OutputState.SILENT
    session.tools = ToolState.IDLE
    return session


class SessionStore:
    """Holds live sessions, and makes them survive a restart."""

    def __init__(self, client=_AUTO, ttl: int = DEFAULT_TTL_SECONDS):
        self._client = _redis() if client is _AUTO else client
        self._ttl = ttl
        self._local: dict[str, ConversationSession] = {}
        self._by_device: dict[str, str] = {}
        self._lock = threading.RLock()
        self._failed = False

    @property
    def durable(self) -> bool:
        """Whether a restart will actually resume anything."""
        return self._client is not None and not self._failed

    # ── the main entry point ────────────────────────────────────────────────
    def get_or_create(self, *, conversation_id: str | None = None,
                      device_id: str | None = None) -> ConversationSession:
        """The session for this conversation, resumed or created.

        Resolution order — most specific first:
          1. an explicit conversation_id
          2. the last conversation this device was in
          3. a new conversation
        """
        with self._lock:
            if conversation_id:
                found = self._get(conversation_id)
                if found is not None:
                    return found

            if device_id and not conversation_id:
                previous = self._by_device.get(device_id)
                if previous is None and self.durable:
                    previous = self._remote_device_lookup(device_id)
                if previous:
                    found = self._get(previous)
                    if found is not None:
                        return found

            session = ConversationSession(device_id=device_id)
            if conversation_id:
                session.conversation_id = conversation_id
            self._remember(session)
            return session

    def _get(self, conversation_id: str) -> ConversationSession | None:
        session = self._local.get(conversation_id)
        if session is not None:
            return session
        payload = self._remote_load(conversation_id)
        session = from_payload(payload) if payload else None
        if session is not None:
            self._local[session.conversation_id] = session
            if session.device_id:
                self._by_device[session.device_id] = session.conversation_id
        return session

    def _remember(self, session: ConversationSession) -> None:
        self._local[session.conversation_id] = session
        if session.device_id:
            self._by_device[session.device_id] = session.conversation_id
        self.save(session)

    # ── persistence ─────────────────────────────────────────────────────────
    def save(self, session: ConversationSession) -> None:
        """Persist the durable half. Never raises — losing persistence must
        not cost a turn."""
        with self._lock:
            self._local[session.conversation_id] = session
            if session.device_id:
                self._by_device[session.device_id] = session.conversation_id
        if not self.durable:
            return
        try:
            key = SESSION_KEY_PREFIX + session.conversation_id
            self._client.setex(key, self._ttl,
                               json.dumps(to_payload(session), default=str))
            if session.device_id:
                self._client.setex(DEVICE_KEY_PREFIX + session.device_id,
                                   self._ttl, session.conversation_id)
        except Exception:  # noqa: BLE001
            self._failed = True

    def _remote_load(self, conversation_id: str) -> dict[str, Any] | None:
        if not self.durable:
            return None
        try:
            raw = self._client.get(SESSION_KEY_PREFIX + conversation_id)
        except Exception:  # noqa: BLE001
            self._failed = True
            return None
        if not raw:
            return None
        try:
            return json.loads(raw)
        except Exception:  # noqa: BLE001
            return None

    def _remote_device_lookup(self, device_id: str) -> str | None:
        if not self.durable:
            return None
        try:
            return self._client.get(DEVICE_KEY_PREFIX + device_id)
        except Exception:  # noqa: BLE001
            self._failed = True
            return None

    # ── housekeeping ────────────────────────────────────────────────────────
    def forget(self, conversation_id: str) -> None:
        with self._lock:
            session = self._local.pop(conversation_id, None)
            if session and session.device_id:
                self._by_device.pop(session.device_id, None)
        if self.durable:
            try:
                self._client.delete(SESSION_KEY_PREFIX + conversation_id)
                if session and session.device_id:
                    self._client.delete(DEVICE_KEY_PREFIX + session.device_id)
            except Exception:  # noqa: BLE001
                self._failed = True

    def active(self) -> list[ConversationSession]:
        with self._lock:
            return list(self._local.values())

    def clear(self) -> None:
        with self._lock:
            self._local.clear()
            self._by_device.clear()


_STORE: SessionStore | None = None


def store() -> SessionStore:
    global _STORE
    if _STORE is None:
        _STORE = SessionStore()
    return _STORE
