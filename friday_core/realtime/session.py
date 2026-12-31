"""Four parallel state tracks — the end of the linear voice loop.

P1.1.1 of plan.exucation.md, implementing `first.talk.md` §1 and §15.

The existing loop is one variable moving through LISTENING -> THINKING ->
SPEAKING -> LISTENING. That single variable is why FRIDAY cannot hold a
natural conversation: being in SPEAKING means not listening, and being in
LISTENING means not yet thinking. No amount of making each stage faster fixes
a structure that forbids overlap.

So there are four INDEPENDENT tracks:

    INPUT    silence -> speech -> possible_end -> committed
    BRAIN    idle -> generating -> waiting_tool / cancelled
    OUTPUT   silent -> synthesizing -> speaking / interrupted
    TOOLS    idle -> running -> completed / failed

and this is an ordinary, valid state:

    INPUT=speech   BRAIN=generating   OUTPUT=speaking   TOOLS=running

She is hearing you, thinking about what you said before, speaking the answer
to the thing before that, and waiting on a tool from earlier — simultaneously.
That is what full duplex means.

**Why the transitions are checked.** Independent does not mean unconstrained.
Two kinds of rule apply:

  * per-track transitions, which encode how a track can actually move —
    notably INPUT possible_end -> speech, which is the "I think we should
    change the... [pause] ...mobile architecture" case that makes simple VAD
    interrupt you like an irritating colleague;

  * cross-track invariants, of which the important one is that OUTPUT cannot
    become `interrupted` while INPUT is silent. Nobody interrupted. A barge-in
    with no speaker is the false-trigger bug that made her cut herself off on
    room noise, and it is now unrepresentable rather than merely unlikely.

The session is thread-safe because the voice path is threaded — the barge
monitor, both TTS workers and the background learner all touch it.
"""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable


class Track(str, Enum):
    INPUT = "input"
    BRAIN = "brain"
    OUTPUT = "output"
    TOOLS = "tools"


class InputState(str, Enum):
    SILENCE = "silence"
    SPEECH = "speech"
    #: VAD thinks the user stopped; the turn detector has not agreed yet. The
    #: whole point of a distinct state — a pause is not an ending.
    POSSIBLE_END = "possible_end"
    COMMITTED = "committed"


class BrainState(str, Enum):
    IDLE = "idle"
    GENERATING = "generating"
    WAITING_TOOL = "waiting_tool"
    CANCELLED = "cancelled"


class OutputState(str, Enum):
    SILENT = "silent"
    SYNTHESIZING = "synthesizing"
    SPEAKING = "speaking"
    INTERRUPTED = "interrupted"


class ToolState(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class InvalidTransition(RuntimeError):
    """A track was asked to move somewhere it cannot go from where it is."""


class InvariantViolation(RuntimeError):
    """A combination of tracks that cannot describe a real conversation."""


# ── per-track transitions ───────────────────────────────────────────────────

_INPUT: dict[InputState, set[InputState]] = {
    InputState.SILENCE: {InputState.SPEECH},
    # possible_end -> speech is the case simple VAD gets wrong: a thinking
    # pause mid-sentence, not the end of a turn.
    InputState.SPEECH: {InputState.POSSIBLE_END, InputState.SILENCE},
    InputState.POSSIBLE_END: {InputState.SPEECH, InputState.COMMITTED,
                              InputState.SILENCE},
    InputState.COMMITTED: {InputState.SILENCE, InputState.SPEECH},
}

_BRAIN: dict[BrainState, set[BrainState]] = {
    BrainState.IDLE: {BrainState.GENERATING},
    BrainState.GENERATING: {BrainState.IDLE, BrainState.WAITING_TOOL,
                            BrainState.CANCELLED},
    BrainState.WAITING_TOOL: {BrainState.GENERATING, BrainState.CANCELLED,
                              BrainState.IDLE},
    BrainState.CANCELLED: {BrainState.IDLE, BrainState.GENERATING},
}

_OUTPUT: dict[OutputState, set[OutputState]] = {
    OutputState.SILENT: {OutputState.SYNTHESIZING},
    # synthesizing -> speaking -> synthesizing is the streaming case: phrase
    # N+1 is being made while phrase N plays.
    OutputState.SYNTHESIZING: {OutputState.SPEAKING, OutputState.SILENT,
                               OutputState.INTERRUPTED},
    OutputState.SPEAKING: {OutputState.SYNTHESIZING, OutputState.SILENT,
                           OutputState.INTERRUPTED},
    OutputState.INTERRUPTED: {OutputState.SILENT},
}

_TOOLS: dict[ToolState, set[ToolState]] = {
    ToolState.IDLE: {ToolState.RUNNING},
    ToolState.RUNNING: {ToolState.COMPLETED, ToolState.FAILED},
    ToolState.COMPLETED: {ToolState.IDLE, ToolState.RUNNING},
    ToolState.FAILED: {ToolState.IDLE, ToolState.RUNNING},
}

_TRANSITIONS: dict[Track, dict] = {
    Track.INPUT: _INPUT,
    Track.BRAIN: _BRAIN,
    Track.OUTPUT: _OUTPUT,
    Track.TOOLS: _TOOLS,
}

_STATE_TYPES: dict[Track, type] = {
    Track.INPUT: InputState,
    Track.BRAIN: BrainState,
    Track.OUTPUT: OutputState,
    Track.TOOLS: ToolState,
}


@dataclass
class ConversationSession:
    """One continuous conversation, with four tracks moving independently.

    Fields follow `first.talk.md` §15: this survives hundreds of audio chunks
    and is NOT recreated per utterance. A new brain per turn is how desktop
    FRIDAY, phone FRIDAY and LiveKit FRIDAY quietly become three slightly
    different people.
    """

    #: A real UUID string, not a readable "conv_..." id. It crosses into
    #: TurnContext, whose conversation_id is a uuid.UUID because it becomes a
    #: Postgres column — and a prefixed id crashed every live voice turn with
    #: a pydantic validation error the moment the desktop started passing its
    #: session through. Readability is not worth a type mismatch at a boundary.
    conversation_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    voice_session_id: str | None = None
    device_id: str | None = None

    input: InputState = InputState.SILENCE
    brain: BrainState = BrainState.IDLE
    output: OutputState = OutputState.SILENT
    tools: ToolState = ToolState.IDLE

    #: The utterance being assembled but not yet committed (P1.3.1).
    draft_turn: dict[str, Any] | None = None
    committed_turn: dict[str, Any] | None = None
    #: Long-running work that has been detached from the conversation (§13).
    running_tools: dict[str, Any] = field(default_factory=dict)
    #: The recent exchange, so a device joining the conversation can pick it up
    #: (§16, P1.5.1). Bounded: this crosses a network and a Redis key, and an
    #: unbounded transcript would eventually be neither.
    transcript: list[dict[str, str]] = field(default_factory=list)
    #: Voice sessions that have held this conversation, oldest first. A handoff
    #: retires the previous one rather than leaving two devices both believing
    #: they are live.
    previous_sessions: list[str] = field(default_factory=list)
    context_summary: str = ""
    last_activity: float = field(default_factory=time.time)
    created_at: float = field(default_factory=time.time)

    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    _listeners: list[Callable[[Track, Any, Any], None]] = field(
        default_factory=list, repr=False)
    _history: list[tuple[float, Track, str, str]] = field(
        default_factory=list, repr=False)

    #: How much of the exchange travels with the conversation.
    MAX_TRANSCRIPT_TURNS = 20

    def record(self, role: str, text: str) -> None:
        """Add one exchange to what travels with the conversation."""
        text = (text or "").strip()
        if not text:
            return
        with self._lock:
            self.transcript.append({"role": role, "text": text})
            if len(self.transcript) > self.MAX_TRANSCRIPT_TURNS:
                del self.transcript[:-self.MAX_TRANSCRIPT_TURNS]
            self.last_activity = time.time()

    # ── moving a track ──────────────────────────────────────────────────────
    def transition(self, track: Track, to_state) -> None:
        """Move one track. Raises rather than silently accepting nonsense.

        Loud failure is deliberate. A state machine that quietly permits
        impossible states is worth less than no state machine, because every
        consumer then has to defend against combinations that were supposed to
        be prevented here.
        """
        expected = _STATE_TYPES[track]
        if not isinstance(to_state, expected):
            raise InvalidTransition(
                f"{track.value} takes {expected.__name__}, got {to_state!r}")

        with self._lock:
            current = getattr(self, track.value)
            if to_state == current:
                return                      # idempotent; not a transition
            allowed = _TRANSITIONS[track].get(current, set())
            if to_state not in allowed:
                raise InvalidTransition(
                    f"{track.value}: {current.value} -> {to_state.value} "
                    f"(allowed: {sorted(s.value for s in allowed) or 'none'})")

            self._check_invariants(track, to_state)
            setattr(self, track.value, to_state)
            self.last_activity = time.time()
            self._history.append(
                (self.last_activity, track, current.value, to_state.value))
            listeners = tuple(self._listeners)

        for listener in listeners:
            try:
                listener(track, current, to_state)
            except Exception:  # noqa: BLE001 — a listener must not break the turn
                pass

    def _check_invariants(self, track: Track, to_state) -> None:
        """Cross-track rules — combinations that cannot describe reality."""
        # Being interrupted requires somebody to have interrupted. A barge-in
        # with a silent input track is the false-trigger that made her cut
        # herself off on room noise; here it is unrepresentable.
        if track is Track.OUTPUT and to_state is OutputState.INTERRUPTED:
            if self.input is InputState.SILENCE:
                raise InvariantViolation(
                    "output cannot be interrupted while input is silent — "
                    "nothing interrupted her")

        # NOTE: "the brain can only be cancelled if it was running" is NOT
        # checked here. The BRAIN table already makes CANCELLED reachable only
        # from GENERATING and WAITING_TOOL, so a check here could never fire —
        # an unreachable guard reads as protection while providing none, and
        # is worse than no guard because it invites trust.

    # ── convenience ─────────────────────────────────────────────────────────
    def snapshot(self) -> dict[str, str]:
        with self._lock:
            return {
                "input": self.input.value,
                "brain": self.brain.value,
                "output": self.output.value,
                "tools": self.tools.value,
            }

    @property
    def is_speaking(self) -> bool:
        with self._lock:
            return self.output in (OutputState.SYNTHESIZING, OutputState.SPEAKING)

    @property
    def is_busy(self) -> bool:
        """Anything at all in flight. NOT a reason to stop listening — that
        conflation is exactly what the old single-variable loop encoded."""
        with self._lock:
            return (self.brain is not BrainState.IDLE
                    or self.output is not OutputState.SILENT
                    or self.tools is ToolState.RUNNING)

    @property
    def can_accept_speech(self) -> bool:
        """Always true. Kept as a named property because the old loop's
        answer was "only when idle", and every caller that used to ask
        `is_busy` before listening should be reading this instead."""
        return True

    def subscribe(self, listener: Callable[[Track, Any, Any], None]) -> None:
        with self._lock:
            self._listeners.append(listener)

    def history(self) -> list[tuple[float, Track, str, str]]:
        with self._lock:
            return list(self._history)

    def reset_turn(self) -> None:
        """Return the per-turn tracks to rest, leaving the CONVERSATION alone.

        Input is untouched on purpose: the user may already be speaking the
        next thing, and clobbering that is how a fast follow-up gets eaten.
        """
        with self._lock:
            if self.brain is not BrainState.IDLE:
                self.brain = BrainState.IDLE
            if self.output is not OutputState.SILENT:
                self.output = OutputState.SILENT
            if self.tools in (ToolState.COMPLETED, ToolState.FAILED):
                self.tools = ToolState.IDLE
            self.draft_turn = None
            self.last_activity = time.time()
