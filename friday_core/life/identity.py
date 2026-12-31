"""Who FRIDAY is, across every restart, model swap and device.

P3.1.1 of plan.exucation.md, implementing `4th-talk.md` §1 and Law L8.

    Today an AI usually wakes up like this: process starts, loads prompt,
    loads memory, "Hello. Apparently I exist again."

    Restart the desktop? Identity remains. Phone takes over? Identity remains.
    Change model? Identity remains. GPT-OSS crashes? **FRIDAY does not die.
    Its reasoning engine failed.**

That last distinction is the whole module, and it is not philosophical
housekeeping — it decides what the system does when something breaks. If
identity lives in the model, a crashed ollama is an amnesia event: the
priorities go, the commitments go, and the next turn starts from "hello". If
identity is a durable record and the model is an organ, a crashed ollama is a
missing organ, and everything about what she was doing survives to be resumed.

L8 states it as a law: GPT-OSS is a component inside FRIDAY, not FRIDAY.

**Not personality text.** `soul.md` already holds how she behaves and the
persona layer already grows it. This is the operational record: which epoch
this is, who she is working for, what she is currently trying to do, what she
has committed to, what is unfinished, and which bodies she currently has. The
two are deliberately separate — a self state that drifted into prose would be
a second soul file, and the one that drifted would be the one nobody edits.

**The epoch counts wakings, and that is the point.** A system that cannot tell
its four-hundredth start from its first has no continuity to speak of; a
system that can say "this is epoch 193, and here is what was open when 192
ended" has exactly the thing §1 is asking for.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

#: Where the record lives by default. A plain file on purpose: identity must
#: survive things that take Redis and Postgres with them, and a durable record
#: that depends on a service is durable exactly as far as that service.
DEFAULT_PATH = Path("persona/self_state.json")


@dataclass
class Commitment:
    """Something FRIDAY said she would do. Outlives the turn that made it."""

    what: str
    made_at: float = field(default_factory=time.time)
    due: float | None = None
    id: str = field(default_factory=lambda: f"cm_{uuid.uuid4().hex[:8]}")
    done: bool = False
    #: Which conversation it was made in, so resuming can find its way back.
    conversation_id: str = ""

    @property
    def overdue(self) -> bool:
        return bool(self.due and not self.done and time.time() > self.due)


@dataclass
class OpenLoop:
    """Something started and not finished. Not a commitment — nobody promised
    it — but leaving it invisible is how work quietly disappears."""

    what: str
    opened_at: float = field(default_factory=time.time)
    id: str = field(default_factory=lambda: f"ol_{uuid.uuid4().hex[:8]}")
    closed: bool = False
    detail: str = ""


@dataclass
class SelfState:
    """§1's durable record."""

    identity: str = "FRIDAY"
    #: How many times she has started. Counting is the continuity.
    instance_epoch: int = 0
    started_at: float = field(default_factory=time.time)
    #: When the PREVIOUS epoch was last seen alive. The gap between that and
    #: `started_at` is how long she was gone, which is the first thing worth
    #: knowing on waking.
    previous_seen_at: float | None = None

    current_role: str = "personal autonomous assistant"
    owner: str = ""
    current_priorities: list[str] = field(default_factory=list)
    commitments: list[Commitment] = field(default_factory=list)
    open_loops: list[OpenLoop] = field(default_factory=list)
    current_devices: list[str] = field(default_factory=list)

    #: The reasoning organ in use. Recorded, NOT part of identity — swapping
    #: it changes this field and nothing else, which is L8 made visible.
    reasoning_model: str = ""
    last_seen_at: float = field(default_factory=time.time)

    # ── what is outstanding ─────────────────────────────────────────────────
    @property
    def active_commitments(self) -> list[Commitment]:
        return [c for c in self.commitments if not c.done]

    @property
    def unfinished_loops(self) -> list[OpenLoop]:
        return [l for l in self.open_loops if not l.closed]

    @property
    def away_seconds(self) -> float:
        """How long she was gone before this epoch started."""
        if self.previous_seen_at is None:
            return 0.0
        return max(0.0, self.started_at - self.previous_seen_at)

    def describe(self) -> str:
        """What she would say about herself, assembled from the record."""
        parts = [f"{self.identity}, epoch {self.instance_epoch}"]
        if self.owner:
            parts.append(f"working for {self.owner}")
        if self.current_priorities:
            parts.append("currently: " + "; ".join(self.current_priorities[:3]))
        outstanding = []
        if self.active_commitments:
            outstanding.append(f"{len(self.active_commitments)} commitment(s)")
        if self.unfinished_loops:
            outstanding.append(f"{len(self.unfinished_loops)} open loop(s)")
        if outstanding:
            parts.append(" and ".join(outstanding) + " outstanding")
        if self.reasoning_model:
            parts.append(f"thinking with {self.reasoning_model}")
        return ". ".join(parts) + "."

    def as_dict(self) -> dict:
        payload = asdict(self)
        payload["active_commitments"] = len(self.active_commitments)
        payload["open_loop_count"] = len(self.unfinished_loops)
        payload["away_seconds"] = round(self.away_seconds, 1)
        return payload


def from_dict(payload: dict) -> SelfState | None:
    """Rebuild from disk. Returns None for anything unusable.

    A corrupt file must not become a plausible identity: waking up as a
    default FRIDAY with epoch 0 and no commitments, while a file on disk says
    otherwise, is worse than refusing — it silently discards everything that
    was outstanding.
    """
    if not isinstance(payload, dict) or not payload.get("identity"):
        return None
    try:
        return SelfState(
            identity=str(payload["identity"]),
            instance_epoch=int(payload.get("instance_epoch", 0)),
            started_at=float(payload.get("started_at") or time.time()),
            previous_seen_at=(float(payload["previous_seen_at"])
                              if payload.get("previous_seen_at") else None),
            current_role=str(payload.get("current_role") or ""),
            owner=str(payload.get("owner") or ""),
            current_priorities=list(payload.get("current_priorities") or []),
            commitments=[Commitment(**c) for c in payload.get("commitments") or []
                         if isinstance(c, dict) and c.get("what")],
            open_loops=[OpenLoop(**l) for l in payload.get("open_loops") or []
                        if isinstance(l, dict) and l.get("what")],
            current_devices=list(payload.get("current_devices") or []),
            reasoning_model=str(payload.get("reasoning_model") or ""),
            last_seen_at=float(payload.get("last_seen_at") or time.time()),
        )
    except Exception:  # noqa: BLE001
        return None


class Identity:
    """The durable self state, and the only thing allowed to write it."""

    def __init__(self, path=DEFAULT_PATH):
        self.path = Path(path)
        self._lock = threading.RLock()
        # Set BEFORE loading: `_load` is what discovers corruption, and
        # assigning False afterwards overwrote the one signal that says the
        # record on disk could not be read.
        self.corrupt = False
        self.state = self._load() or SelfState()

    # ── waking ──────────────────────────────────────────────────────────────
    def wake(self, *, owner: str = "", model: str = "",
             devices=None) -> SelfState:
        """Start a new epoch, carrying everything that was outstanding.

        Everything about WHO she is and WHAT was open survives; only the
        session facts change. That is the difference between resuming and
        being reinstantiated.
        """
        with self._lock:
            previous = self.state
            # Only when there WAS a previous epoch. Epoch 0 never ran, so
            # "how long was I gone" has no answer, and reporting a few
            # microseconds would claim she had been away.
            self.state.previous_seen_at = (previous.last_seen_at
                                           if previous.instance_epoch > 0
                                           else None)
            self.state.instance_epoch = previous.instance_epoch + 1
            self.state.started_at = time.time()
            self.state.last_seen_at = time.time()
            if owner:
                self.state.owner = owner
            if model:
                # Recorded, not identity-defining. Swapping the model changes
                # this line and nothing else — L8, made visible.
                self.state.reasoning_model = model
            if devices is not None:
                self.state.current_devices = list(devices)
            self._save()
            return self.state

    def touch(self) -> None:
        """Record that she is still alive, so the next epoch knows how long
        she was gone."""
        with self._lock:
            self.state.last_seen_at = time.time()
            self._save()

    # ── what she is doing ───────────────────────────────────────────────────
    def commit(self, what: str, *, due: float | None = None,
               conversation_id: str = "") -> Commitment:
        commitment = Commitment(what=what, due=due,
                                conversation_id=conversation_id)
        with self._lock:
            self.state.commitments.append(commitment)
            self._save()
        return commitment

    def complete(self, commitment_id: str) -> bool:
        with self._lock:
            for commitment in self.state.commitments:
                if commitment.id == commitment_id and not commitment.done:
                    commitment.done = True
                    self._save()
                    return True
            return False

    def open_loop(self, what: str, detail: str = "") -> OpenLoop:
        loop = OpenLoop(what=what, detail=detail)
        with self._lock:
            self.state.open_loops.append(loop)
            self._save()
        return loop

    def close_loop(self, loop_id: str) -> bool:
        with self._lock:
            for loop in self.state.open_loops:
                if loop.id == loop_id and not loop.closed:
                    loop.closed = True
                    self._save()
                    return True
            return False

    def set_priorities(self, priorities) -> None:
        with self._lock:
            self.state.current_priorities = list(priorities)
            self._save()

    def attach_device(self, device: str) -> None:
        with self._lock:
            if device and device not in self.state.current_devices:
                self.state.current_devices.append(device)
                self._save()

    def detach_device(self, device: str) -> None:
        with self._lock:
            if device in self.state.current_devices:
                self.state.current_devices.remove(device)
                self._save()

    # ── disk ────────────────────────────────────────────────────────────────
    def _load(self) -> SelfState | None:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except Exception:  # noqa: BLE001
            # Unreadable, not absent. Handled by the caller checking `corrupt`
            # — silently starting fresh would discard everything outstanding.
            self.corrupt = True
            return None
        state = from_dict(payload)
        if state is None:
            self.corrupt = True
        return state

    def _save(self) -> None:
        """Write atomically.

        A half-written self state is worse than none: it survives the restart
        it was supposed to survive and comes back as a corrupt identity, which
        is the one failure this file exists to prevent.
        """
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload = json.dumps(asdict(self.state), indent=2, default=str)
            handle, temporary = tempfile.mkstemp(dir=str(self.path.parent),
                                                 suffix=".tmp")
            try:
                with os.fdopen(handle, "w", encoding="utf-8") as out:
                    out.write(payload)
                os.replace(temporary, self.path)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
        except Exception:  # noqa: BLE001 — never let bookkeeping break a boot
            pass


_IDENTITY: Identity | None = None
_LOCK = threading.Lock()


def identity(path=DEFAULT_PATH) -> Identity:
    global _IDENTITY
    with _LOCK:
        if _IDENTITY is None:
            _IDENTITY = Identity(path)
        return _IDENTITY


def reset() -> None:
    global _IDENTITY
    with _LOCK:
        _IDENTITY = None
