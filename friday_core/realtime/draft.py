"""The draft turn — what you are saying, before it counts as said.

P1.3.1 of plan.exucation.md, implementing `first.talk.md` §4.

    Acceptance: partial text is observable mid-utterance; commit happens once.

Today a partial transcript exists only as a string handed to a callback and
kept on `_PartialDispatcher.latest_text` for the turn detector to peek at. It
has no identity, no history, no committed/uncommitted distinction, and no
notion of having been superseded. Everything downstream that wants to react to
speech-in-progress — preemptive generation (P1.3.2), the interruption path,
the HUD — has to invent its own bookkeeping around that string.

**Partials are revisions, not appends.** Whisper re-transcribes the whole
buffer on each pass, so the text can shrink, change entirely, or briefly get
worse:

    "the back"
    "the backend"
    "the back end is"          <- the earlier words changed
    "the backend is healthy"

Anything that concatenates partials produces "the back the backend the back
end is". So a draft holds the CURRENT best text and the history of how it got
there, and callers read `text`, never a stream of deltas.

**Commit happens exactly once, and this is not a formality.** Three things
race to end an utterance: the turn detector agreeing the pause is an ending,
the max-seconds ceiling firing, and a barge-in capture handing over audio
mid-flight. Each has, historically, been a separate code path with its own
idea of when a turn was over. Committing twice means answering twice; the
project has already watched a cascade of fallbacks answering fallbacks.

**An abandoned draft must be discarded, not left lying around.** If the user
trails off and never finishes, the draft is dropped. A draft that survives
into the next utterance is how she ends up answering something said two turns
ago.

**The committed text is not necessarily the last partial.** Partials come from
a fast pass; the final transcription is a better one. `commit()` therefore
accepts the authoritative text and records whether it differed — a large
divergence is evidence that anything built on partials (preemptive generation)
was speculating on the wrong words.
"""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable


class DraftState(str, Enum):
    #: Accumulating partials. Nothing downstream may act on it as final.
    OPEN = "open"
    #: The turn detector agreed; the text is the user's turn.
    COMMITTED = "committed"
    #: Trailed off, was self-voice, or was superseded. Never becomes a turn.
    ABANDONED = "abandoned"


@dataclass(frozen=True)
class Revision:
    """One partial transcription, with when it arrived."""

    text: str
    at: float
    #: Seconds since the draft opened — what preemptive generation budgets on.
    elapsed: float


@dataclass
class DraftTurn:
    """One utterance in progress.

    Observable while it is being said, committed exactly once, and inert
    afterwards. Thread-safe because the partial dispatcher, the turn detector
    and the barge monitor all touch it from different threads.
    """

    id: str = field(default_factory=lambda: f"draft_{uuid.uuid4().hex[:12]}")
    opened_at: float = field(default_factory=time.time)
    state: DraftState = DraftState.OPEN

    #: Best current text. Replaced wholesale by each partial, never appended.
    text: str = ""
    revisions: list[Revision] = field(default_factory=list)

    committed_text: str = ""
    committed_at: float | None = None
    commit_reason: str = ""
    abandon_reason: str = ""

    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    _observers: list[Callable[["DraftTurn"], None]] = field(
        default_factory=list, repr=False)

    # ── while it is being said ──────────────────────────────────────────────
    def revise(self, text: str) -> bool:
        """Record a partial transcription. Returns whether anything changed.

        Ignored once the draft is closed: a partial that arrives after the
        commit is describing audio that has already become a turn, and letting
        it through would silently rewrite what the user said.
        """
        text = (text or "").strip()
        with self._lock:
            if self.state is not DraftState.OPEN:
                return False
            if text == self.text:
                # Whisper re-emits the same text constantly. Recording it as a
                # revision would bury the actual changes in noise.
                return False
            now = time.time()
            self.text = text
            self.revisions.append(
                Revision(text=text, at=now, elapsed=now - self.opened_at))
        self._notify()
        return True

    @property
    def is_open(self) -> bool:
        return self.state is DraftState.OPEN

    @property
    def age_seconds(self) -> float:
        return time.time() - self.opened_at

    @property
    def stable_for(self) -> float:
        """How long the text has been unchanged.

        The signal preemptive generation (P1.3.2) needs: a transcript that has
        stopped moving is one worth speculating on, whereas one still being
        revised is not.
        """
        with self._lock:
            if not self.revisions:
                return self.age_seconds
            return time.time() - self.revisions[-1].at

    # ── ending it ───────────────────────────────────────────────────────────
    def commit(self, text: str | None = None, *, reason: str = "") -> bool:
        """Turn the draft into the user's turn. Returns whether THIS call did it.

        Idempotent on purpose. The turn detector, the max-seconds ceiling and
        the barge-in handover all end utterances, and each was historically its
        own code path with its own idea of when a turn was over. A second
        commit returning False is how "committed twice" becomes "answered
        twice" only in a test, not in the room.
        """
        with self._lock:
            if self.state is not DraftState.OPEN:
                return False
            self.state = DraftState.COMMITTED
            # The final transcription is a better pass than the partials; when
            # it is missing, the best partial is all there is.
            self.committed_text = (text if text is not None else self.text).strip()
            self.committed_at = time.time()
            self.commit_reason = reason
        self._notify()
        return True

    def abandon(self, reason: str = "") -> bool:
        """Discard the draft. Returns whether THIS call did it.

        A draft that is neither committed nor abandoned lingers into the next
        utterance, which is how she answers something said two turns ago.
        """
        with self._lock:
            if self.state is not DraftState.OPEN:
                return False
            self.state = DraftState.ABANDONED
            self.abandon_reason = reason
        self._notify()
        return True

    # ── what actually happened ──────────────────────────────────────────────
    @property
    def committed(self) -> bool:
        return self.state is DraftState.COMMITTED

    @property
    def drifted(self) -> bool:
        """Whether the final text differs from what the partials predicted.

        Anything that acted on the draft before commit — preemptive generation
        above all — was speculating on words that turned out to be wrong.
        """
        if not self.committed:
            return False
        return _normalise(self.committed_text) != _normalise(self.text)

    @property
    def duration(self) -> float | None:
        if self.committed_at is None:
            return None
        return self.committed_at - self.opened_at

    def snapshot(self) -> dict:
        """Observable state, for the HUD, the dashboard and spans."""
        with self._lock:
            return {
                "id": self.id,
                "state": self.state.value,
                "text": self.text,
                "committed_text": self.committed_text,
                "revisions": len(self.revisions),
                "age_seconds": round(self.age_seconds, 3),
                "stable_for": round(self.stable_for, 3),
                "drifted": self.drifted,
                "reason": self.commit_reason or self.abandon_reason,
            }

    # ── observers ───────────────────────────────────────────────────────────
    def observe(self, fn: Callable[["DraftTurn"], None]) -> Callable[[], None]:
        """Watch the draft. Returns an unsubscribe callable."""
        with self._lock:
            self._observers.append(fn)

        def _off() -> None:
            with self._lock:
                if fn in self._observers:
                    self._observers.remove(fn)

        return _off

    def _notify(self) -> None:
        with self._lock:
            observers = list(self._observers)
        for fn in observers:
            try:
                fn(self)
            except Exception:  # noqa: BLE001
                # An observer is a spectator. A HUD that throws must not stop
                # the user's sentence from being committed.
                pass


class DraftAssembler:
    """Holds the one draft in progress and guarantees there is only one.

    Two overlapping drafts is two turns from one utterance — the shape of the
    self-sustaining conversation this project has already had. Opening a new
    draft abandons any predecessor explicitly, with a reason, rather than
    letting it be garbage-collected in an unknown state.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._current: DraftTurn | None = None
        self._committed: list[DraftTurn] = []
        self.abandoned = 0

    @property
    def current(self) -> DraftTurn | None:
        return self._current

    def open(self) -> DraftTurn:
        with self._lock:
            previous = self._current
            if previous is not None and previous.is_open:
                previous.abandon("superseded by a new utterance")
                self.abandoned += 1
            self._current = DraftTurn()
            return self._current

    def revise(self, text: str) -> bool:
        draft = self._current
        if draft is None:
            # A partial with no draft open means the utterance already ended.
            # Opening one here would resurrect it.
            return False
        return draft.revise(text)

    def commit(self, text: str | None = None, *, reason: str = "") -> DraftTurn | None:
        """Commit the draft in progress. Returns it, or None if there was
        nothing open to commit — which is not an error, it is the second
        caller in a race losing cleanly."""
        with self._lock:
            draft = self._current
            if draft is None or not draft.is_open:
                return None
            if not draft.commit(text, reason=reason):
                return None
            self._committed.append(draft)
            self._current = None
            return draft

    def abandon(self, reason: str = "") -> DraftTurn | None:
        with self._lock:
            draft = self._current
            if draft is None or not draft.is_open:
                return None
            draft.abandon(reason)
            self.abandoned += 1
            self._current = None
            return draft

    @property
    def committed_turns(self) -> list[DraftTurn]:
        return list(self._committed)

    @property
    def text(self) -> str:
        """The utterance in progress, or empty. What the turn detector reads."""
        draft = self._current
        return draft.text if draft is not None else ""


def _normalise(text: str) -> str:
    return " ".join((text or "").lower().split())
