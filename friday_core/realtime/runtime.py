"""The authoritative Conversation Runtime — one FRIDAY, many transports.

P1.1.3 of plan.exucation.md (DECISION-4), implementing `first.talk.md` §15.

Today FRIDAY builds a brain three times:

    apps/api/main.py:187        ConversationOrchestrator(phone=phone_hub)
    apps/agent/main.py:254      ConversationOrchestrator(cfg=cfg)
    backend/friday/assistant.py ConversationOrchestrator(...)

Three orchestrators means three memories, three personas, three sets of tool
state and three conversation histories. `first.talk.md` §15 names the
consequence exactly:

    Desktop Friday / Phone Friday / LiveKit Friday quietly become three
    slightly different people.

That is not a hypothetical. It is the same failure this project has already
met in a smaller form — two STT engines where the weaker one was the one
actually running, two launcher implementations where the unverified one was
live, two copies of "is the model on the GPU?". Every time, the duplicate
that mattered was the one nobody was looking at.

So: ONE runtime per PROCESS owns the conversation, and every transport in
that process shares it. Transports carry audio and text to it and render what
comes back. The division is:

    THE RUNTIME OWNS              A TRANSPORT OWNS
    conversation sessions         a socket, a room, a microphone
    turn execution                encoding and decoding
    memory, persona, tools        presenting output to a human
    the brain                     nothing about what FRIDAY thinks

A transport that decides anything about a turn has stopped being a transport.
`MediaAdapter` below states that as an interface so the boundary is checkable
rather than aspirational.

**What this does NOT yet do, stated plainly.** FRIDAY currently runs as three
OS processes (uvicorn, the LiveKit worker, the desktop voice loop), and a
process-global cannot span them. So after this change each process has exactly
one brain instead of possibly several, and all of them share one CONVERSATION
through the Redis-backed session store — but the brain instances themselves
are still separate. Full unification means either running the runtime as a
service the others call, or collapsing the processes; both are larger changes
than this task, and claiming otherwise would be the kind of overstatement this
codebase keeps getting bitten by.

**Migration, deliberately incremental.** The runtime wraps the existing
`ConversationOrchestrator` rather than replacing it. Behaviour is unchanged;
what changes is that there is now one instance to share. Rewriting the
orchestrator AND unifying the entry points in one step would make any
regression impossible to attribute — and this codebase has already lost hours
to exactly that (a bogus TTS error removed in the same change as the retry
that depended on it).
"""
from __future__ import annotations

import threading
from typing import Any, Protocol, runtime_checkable

from friday_core.realtime.session import ConversationSession
from friday_core.realtime.store import SessionStore, store as default_store


@runtime_checkable
class MediaAdapter(Protocol):
    """What a transport must provide — and, by omission, what it must not do.

    There is no `think()`, no `decide()`, no `orchestrator`. A transport that
    reaches for one of those has stopped being a transport, which is the
    condition this protocol exists to make visible.
    """

    #: Stable name for traces and logs: "livekit", "websocket", "desktop".
    name: str

    def deliver_text(self, session: ConversationSession, text: str) -> None:
        """Show the user words (chat bubble, transcript, screen)."""

    def deliver_speech(self, session: ConversationSession, text: str) -> None:
        """Say words out loud, or hand them to whatever does."""


class ConversationRuntime:
    """The single owner of conversations on this machine.

    Wraps the existing orchestrator so this can land without changing
    behaviour; the point today is that everyone shares ONE.
    """

    def __init__(self, orchestrator: Any, sessions: SessionStore | None = None):
        self._orchestrator = orchestrator
        self._sessions = sessions if sessions is not None else default_store()
        self._adapters: dict[str, MediaAdapter] = {}
        self._lock = threading.RLock()

    # ── transports ──────────────────────────────────────────────────────────
    def register_adapter(self, adapter: MediaAdapter) -> None:
        with self._lock:
            self._adapters[adapter.name] = adapter

    def adapter(self, name: str) -> MediaAdapter | None:
        with self._lock:
            return self._adapters.get(name)

    # ── conversations ───────────────────────────────────────────────────────
    def session_for(self, *, conversation_id: str | None = None,
                    device_id: str | None = None) -> ConversationSession:
        """The session this turn belongs to — resumed, not recreated."""
        return self._sessions.get_or_create(
            conversation_id=conversation_id, device_id=device_id)

    def attach(self, *, device_id: str, conversation_id: str | None = None,
               voice_session_id: str | None = None):
        """A device takes over a conversation (P1.5.1, `first.talk.md` §16).

        Returns `(session, handoff)`. The conversation id does not change —
        that is the entire point — and the previous voice session is retired
        so two devices do not both believe they are live, which would mean two
        microphones, two speakers, and her own voice arriving from a room she
        is not in.
        """
        from friday_core.realtime.handoff import hand_off

        session = self.session_for(conversation_id=conversation_id,
                                   device_id=device_id)
        handoff = hand_off(session, device_id=device_id,
                           voice_session_id=voice_session_id)
        self._sessions.save(session)
        return session, handoff

    def resume_note(self, session: ConversationSession) -> str | None:
        """What she is told when someone says "continue" on a new device."""
        from friday_core.realtime.handoff import resume_prompt

        return resume_prompt(session)

    # ── turns ───────────────────────────────────────────────────────────────
    def process_turn(self, text: str, *, session: ConversationSession | None = None,
                     source: str = "pc", **kwargs) -> Any:
        """Run one turn against the authoritative brain.

        Signature intentionally mirrors ConversationOrchestrator.process_turn
        so call sites can move over one at a time rather than in a single
        change nobody can review.
        """
        if session is not None:
            # Only if it is one. The orchestrator hands this to TurnContext,
            # whose conversation_id is a uuid.UUID, and a value that is not
            # one raises inside pydantic on the way to the kernel — which
            # presented as every live voice turn crashing. Dropping it costs
            # the correlation for that turn; passing it costs the turn.
            conversation_id = session.conversation_id
            try:
                import uuid as _uuid

                _uuid.UUID(str(conversation_id))
            except (ValueError, AttributeError, TypeError):
                conversation_id = None
            if conversation_id:
                kwargs.setdefault("conversation_id", conversation_id)
        result = self._orchestrator.process_turn(text, source=source, **kwargs)
        if session is not None:
            session.committed_turn = {
                "text": text,
                "display_text": getattr(result, "display_text", ""),
                "speech_text": getattr(result, "speech_text", ""),
            }
            # The exchange travels with the conversation (P1.5.1). A shared
            # conversation_id that resolves to an empty session is a handoff
            # in name only — "continue" would be answered with "continue
            # what?".
            session.record("user", text)
            session.record("assistant", getattr(result, "speech_text", "")
                           or getattr(result, "display_text", ""))
            self._sessions.save(session)
        return result

    def __getattr__(self, name: str) -> Any:
        """Delegate anything not yet lifted onto the runtime.

        A migration seam, not a design: it lets call sites move to the runtime
        before every orchestrator responsibility has an explicit method here.
        Each attribute that turns out to be load-bearing should graduate to a
        real method; the ones that never get used can simply disappear when
        the orchestrator is finally absorbed.
        """
        return getattr(self._orchestrator, name)


_RUNTIME: ConversationRuntime | None = None
_RUNTIME_LOCK = threading.Lock()


def runtime() -> ConversationRuntime | None:
    """The process's runtime, if one has been installed."""
    return _RUNTIME


def install(orchestrator: Any,
            sessions: SessionStore | None = None) -> ConversationRuntime:
    """Make this orchestrator the authoritative one for the process.

    Idempotent, and deliberately so: two components racing to install must not
    produce two runtimes, because that is the exact bug this module exists to
    remove. The first one wins and everyone else gets it.
    """
    global _RUNTIME
    with _RUNTIME_LOCK:
        if _RUNTIME is None:
            _RUNTIME = ConversationRuntime(orchestrator, sessions=sessions)
        return _RUNTIME


def reset() -> None:
    """Drop the installed runtime. For tests and process shutdown."""
    global _RUNTIME
    with _RUNTIME_LOCK:
        _RUNTIME = None
