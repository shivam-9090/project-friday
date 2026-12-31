"""Object permanence — things that exist when nobody is looking at them.

P3.3.2 of plan.exucation.md, implementing `4th-talk.md` §13.

    If you're working on terminal A, browser tab B, GitHub issue C, phone
    conversation D — and disappear for twenty minutes, those things shouldn't
    vanish conceptually.

    FRIDAY knows these are persistent objects in its world. **Not just strings
    from old chat messages.**

    Acceptance: after a 20-minute absence, "where were we?" resolves to
    entities, not to chat scrollback.

The last line of §13 is the specification, and the difference is sharper than
it sounds. Chat scrollback answers "what did we say"; an entity graph answers
"what exists". Those give different answers to the same question, and only one
of them is still true after twenty minutes: the conversation about the APK
build is a fixed record of the past, while the APK build either finished or
did not.

Resuming from scrollback also means re-reading a transcript to work out state
that was already known — the model reconstructing, from prose, facts the
system had structured. That is the Workstream C failure wearing a different
hat.

**An entity is not a memory.** Memories accumulate and are searched; entities
have a current state that changes. "APK candidate #17" is one object whose
status moves from building to testing to rejected — three notes in a vault
about it would be three claims to reconcile, and this project has already seen
what reconciling accumulated notes gets you.

**Staleness is not deletion.** An entity nobody has touched for a week is
probably finished and definitely not current, but forgetting it means "where
were we?" silently loses the branch you abandoned on Friday. It is ranked
down, not removed.
"""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum


class Kind(str, Enum):
    """§13's own list. Open at the edges — unlike drives and faculties, the
    set of THINGS in a world is not something a designer can enumerate in
    advance, and refusing to record an unfamiliar object is how the graph ends
    up describing a world nobody works in."""

    PROJECT = "project"
    REPOSITORY = "repository"
    BRANCH = "branch"
    BUILD = "build"
    DEVICE = "device"
    SESSION = "session"
    ISSUE = "issue"
    FILE = "file"
    SERVICE = "service"
    TASK = "task"
    OTHER = "other"


class Status(str, Enum):
    ACTIVE = "active"
    #: Started and stopped without finishing. The state most worth
    #: remembering, and the one scrollback is worst at reconstructing.
    PAUSED = "paused"
    DONE = "done"
    FAILED = "failed"
    #: Nobody has touched it in a long time. Not deleted — see the docstring.
    STALE = "stale"


#: Untouched for this long and an entity stops being current. A working day,
#: because the thing you abandoned on Friday is exactly what "where were we?"
#: should still surface on Monday.
STALE_AFTER = 8 * 3600.0


@dataclass
class Entity:
    """One persistent object in FRIDAY's world."""

    name: str
    kind: Kind = Kind.OTHER
    status: Status = Status.ACTIVE
    detail: str = ""
    #: What this belongs to — a branch's repository, a build's project. Names,
    #: not references, so a partially-known graph is still usable.
    parent: str = ""
    id: str = field(default_factory=lambda: f"ent_{uuid.uuid4().hex[:10]}")
    created_at: float = field(default_factory=time.time)
    touched_at: float = field(default_factory=time.time)
    #: Where it came from — a trace, a conversation, a tool. So "how do I know
    #: about this?" is answerable, which is the same discipline as evidence.
    source: str = ""

    def idle(self, now: float | None = None) -> float:
        return (now if now is not None else time.time()) - self.touched_at

    def current(self, now: float | None = None) -> bool:
        """Whether this is still part of what is going on."""
        if self.status in (Status.DONE, Status.FAILED):
            return False
        return self.idle(now) < STALE_AFTER

    def effective_status(self, now: float | None = None) -> Status:
        if self.status in (Status.DONE, Status.FAILED):
            return self.status
        return Status.STALE if self.idle(now) >= STALE_AFTER else self.status

    def describe(self, now: float | None = None) -> str:
        status = self.effective_status(now)
        line = f"{self.kind.value} {self.name} — {status.value}"
        if self.detail:
            line += f" ({self.detail})"
        return line + f", last touched {_ago(self.idle(now))}"

    def as_dict(self, now: float | None = None) -> dict:
        return {"id": self.id, "name": self.name, "kind": self.kind.value,
                "status": self.effective_status(now).value,
                "detail": self.detail, "parent": self.parent,
                "source": self.source, "idle_seconds": round(self.idle(now), 1),
                "current": self.current(now)}


class EntityGraph:
    """The persistent objects, and what belongs to what."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._entities: dict[str, Entity] = {}

    # ── recording ───────────────────────────────────────────────────────────
    def note(self, name: str, *, kind: Kind = Kind.OTHER, status=None,
             detail: str = "", parent: str = "", source: str = "") -> Entity:
        """Record or update an object.

        Updating rather than appending is the whole difference from a memory
        store: "APK candidate #17" is ONE object whose status moves, not three
        notes to reconcile later.
        """
        with self._lock:
            existing = self._by_name(name)
            if existing is None:
                entity = Entity(name=name, kind=kind, detail=detail,
                                parent=parent, source=source,
                                status=status or Status.ACTIVE)
                self._entities[entity.id] = entity
                return entity

            existing.touched_at = time.time()
            if status is not None:
                existing.status = status
            elif existing.status is Status.STALE:
                # Touched again, so it is current again. Staleness is a
                # function of time, not a verdict it has to be released from.
                existing.status = Status.ACTIVE
            if detail:
                existing.detail = detail
            if parent:
                existing.parent = parent
            if kind is not Kind.OTHER:
                existing.kind = kind
            return existing

    def touch(self, name: str) -> Entity | None:
        with self._lock:
            entity = self._by_name(name)
            if entity is not None:
                entity.touched_at = time.time()
                if entity.status is Status.STALE:
                    entity.status = Status.ACTIVE
            return entity

    def _by_name(self, name: str) -> Entity | None:
        return next((e for e in self._entities.values() if e.name == name), None)

    def get(self, name: str) -> Entity | None:
        return self._by_name(name)

    def forget(self, name: str) -> bool:
        """Deliberate removal. Not what happens to stale things."""
        with self._lock:
            entity = self._by_name(name)
            if entity is None:
                return False
            del self._entities[entity.id]
            return True

    # ── reading ─────────────────────────────────────────────────────────────
    def all(self) -> list[Entity]:
        return list(self._entities.values())

    def current(self, now: float | None = None) -> list[Entity]:
        """What is still going on, most recently touched first."""
        return sorted((e for e in self._entities.values() if e.current(now)),
                      key=lambda e: -e.touched_at)

    def children_of(self, name: str) -> list[Entity]:
        return sorted((e for e in self._entities.values() if e.parent == name),
                      key=lambda e: e.name)

    def of_kind(self, kind: Kind) -> list[Entity]:
        return [e for e in self._entities.values() if e.kind is kind]

    def where_were_we(self, *, limit: int = 6,
                      now: float | None = None) -> str:
        """§13's question, answered from objects rather than scrollback.

        Chat scrollback answers "what did we say"; this answers "what exists".
        Only one of those is still true after twenty minutes.
        """
        current = self.current(now)
        if not current:
            return "nothing is open."

        lines = []
        for entity in current[:limit]:
            lines.append("  " + entity.describe(now))
        paused = [e for e in current if e.effective_status(now) is Status.PAUSED]
        header = f"{len(current)} thing(s) open"
        if paused:
            # Paused work is the state scrollback is worst at reconstructing,
            # and the most likely answer to "where were we".
            header += f", {len(paused)} paused"
        return header + ":\n" + "\n".join(lines)

    def as_dict(self, now: float | None = None) -> dict:
        return {"entities": [e.as_dict(now) for e in self.all()],
                "current": [e.name for e in self.current(now)],
                "summary": self.where_were_we(now=now)}


def _ago(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f}s ago"
    if seconds < 5400:
        return f"{seconds / 60:.0f}m ago"
    if seconds < 172800:
        return f"{seconds / 3600:.0f}h ago"
    return f"{seconds / 86400:.0f}d ago"


_GRAPH: EntityGraph | None = None
_LOCK = threading.Lock()


def entities() -> EntityGraph:
    global _GRAPH
    with _LOCK:
        if _GRAPH is None:
            _GRAPH = EntityGraph()
        return _GRAPH


def reset() -> None:
    global _GRAPH
    with _LOCK:
        _GRAPH = None
