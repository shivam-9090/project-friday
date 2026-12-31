"""One body, several devices — not several integrations.

P3.1.2 of plan.exucation.md, implementing `4th-talk.md` §2.

    We have been thinking: phone, PC, earbuds, server, camera — as separate
    integrations. Instead FRIDAY should think of them as its current body.

    Now you can walk away from the PC and FRIDAY doesn't conceptually change
    systems. Its **body configuration changed**.

    Acceptance: unplugging earbuds changes `speech.provider` without any
    conceptual "system change"; the trace shows a body reconfiguration event,
    not a session restart.

The acceptance criterion is a statement about how the code is SHAPED, not
about what it does. Both designs produce sound from a different speaker. The
difference is whether the system understood that as "the same body, a
different organ" or as "a new session on a new device" — and the second one
takes the conversation, the priorities and the open loops with it every time
you take your headphones off.

So the faculties are fixed — hearing, speech, vision, hands, position — and
devices come and go beneath them. A faculty always exists; what changes is
which organ is currently serving it and how well.

**A faculty with no provider is IMPAIRED, not absent.** She still has hearing
when the microphone is unplugged; she cannot currently hear. The distinction
matters because "no hearing faculty" invites code that skips the concept
entirely, while "hearing is impaired" is a state something can act on — and
P3.2.2's drives are exactly the something.

**Quality is not availability.** Earbuds at 0.4 and a desktop microphone at
0.9 are both available; one of them is why she keeps mishearing you. Recording
only presence throws away the fact that explains the symptom.
"""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum


class Faculty(str, Enum):
    """§2's body plan. Fixed, like the drive set and for the same reason: a
    faculty that can be invented at runtime is a body part something else
    decided she has."""

    HEARING = "hearing"
    SPEECH = "speech"
    VISION = "vision"
    #: Everything that acts on the world — automation, terminal, browser,
    #: android actions, cloud APIs.
    HANDS = "hands"
    #: Where the body is. §2 calls it mobility.
    POSITION = "position"


class Organ(str, Enum):
    """Internal organs — §2's own word. Not faculties: nobody perceives with
    Postgres. They are the things that must be alive for the faculties to
    work, which is why they are listed separately and watched separately."""

    DATABASE = "postgres"
    CACHE = "redis"
    REASONING = "ollama"
    RUNTIME = "runtime"
    STT = "stt"
    TTS = "tts"
    WORKERS = "workers"


class Health(str, Enum):
    AVAILABLE = "available"
    #: Present but working badly. A microphone at 0.3 is not absent.
    DEGRADED = "degraded"
    #: The faculty exists; nothing is currently serving it.
    IMPAIRED = "impaired"


#: Below this, an organ is serving a faculty badly enough to explain symptoms.
DEGRADED_BELOW = 0.6


@dataclass
class Provider:
    """One device or service currently serving a faculty."""

    device: str
    quality: float = 1.0
    detail: str = ""
    since: float = field(default_factory=time.time)

    @property
    def health(self) -> Health:
        return Health.DEGRADED if self.quality < DEGRADED_BELOW else Health.AVAILABLE


@dataclass
class FacultyState:
    """What is currently serving one faculty."""

    faculty: Faculty
    providers: list[Provider] = field(default_factory=list)

    @property
    def primary(self) -> Provider | None:
        """The best available organ. Ties go to the most recently attached,
        because a device you just plugged in is a device you meant to use."""
        if not self.providers:
            return None
        return max(self.providers, key=lambda p: (p.quality, p.since))

    @property
    def health(self) -> Health:
        best = self.primary
        return Health.IMPAIRED if best is None else best.health

    @property
    def provider(self) -> str:
        best = self.primary
        return best.device if best is not None else ""

    @property
    def quality(self) -> float:
        best = self.primary
        return best.quality if best is not None else 0.0

    def as_dict(self) -> dict:
        return {"provider": self.provider, "quality": round(self.quality, 3),
                "health": self.health.value,
                "providers": [asdict(p) for p in self.providers]}


@dataclass
class Reconfiguration:
    """A body change. §2's "body configuration changed", recorded as such.

    The acceptance criterion asks that the trace show one of these rather than
    a session restart, so it exists as its own object with its own name — a
    reconfiguration that was only a log line would be indistinguishable from
    the thing it is meant not to be.
    """

    faculty: Faculty
    was: str
    now: str
    reason: str = ""
    id: str = field(default_factory=lambda: f"body_{uuid.uuid4().hex[:8]}")
    at: float = field(default_factory=time.time)

    @property
    def lost(self) -> bool:
        return bool(self.was and not self.now)

    @property
    def gained(self) -> bool:
        return bool(self.now and not self.was)

    def __str__(self) -> str:  # pragma: no cover - debugging convenience
        if self.lost:
            return f"{self.faculty.value}: lost {self.was}"
        if self.gained:
            return f"{self.faculty.value}: now using {self.now}"
        return f"{self.faculty.value}: {self.was} -> {self.now}"

    def as_dict(self) -> dict:
        return {"id": self.id, "faculty": self.faculty.value, "was": self.was,
                "now": self.now, "reason": self.reason, "at": self.at,
                "event": "body_reconfiguration"}


class BodyState:
    """The live body: which organs are serving which faculties, right now."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.faculties = {f: FacultyState(faculty=f) for f in Faculty}
        self.organs: dict[Organ, Health] = {}
        #: Every change, so "when did the microphone change?" is answerable.
        self.history: list[Reconfiguration] = []
        self.max_history = 200

    # ── attaching and losing organs ─────────────────────────────────────────
    def attach(self, faculty: Faculty, device: str, *, quality: float = 1.0,
               detail: str = "", reason: str = "") -> Reconfiguration | None:
        """Plug something in. Returns the reconfiguration, if anything changed."""
        with self._lock:
            state = self.faculties[faculty]
            before = state.provider
            state.providers = [p for p in state.providers if p.device != device]
            state.providers.append(Provider(device=device, quality=quality,
                                            detail=detail))
            return self._record(faculty, before, state.provider, reason)

    def detach(self, faculty: Faculty, device: str,
               reason: str = "") -> Reconfiguration | None:
        """Unplug something. The faculty remains; it may now be impaired."""
        with self._lock:
            state = self.faculties[faculty]
            before = state.provider
            state.providers = [p for p in state.providers if p.device != device]
            return self._record(faculty, before, state.provider, reason)

    def set_quality(self, faculty: Faculty, device: str,
                    quality: float) -> Reconfiguration | None:
        """A device still present but working worse. Earbuds at 0.4 and a
        desktop microphone at 0.9 are both available; one of them is why she
        keeps mishearing you."""
        with self._lock:
            state = self.faculties[faculty]
            before = state.provider
            for provider in state.providers:
                if provider.device == device:
                    provider.quality = float(quality)
            return self._record(faculty, before, state.provider, "quality changed")

    def _record(self, faculty: Faculty, before: str, after: str,
                reason: str) -> Reconfiguration | None:
        if before == after:
            return None
        change = Reconfiguration(faculty=faculty, was=before, now=after,
                                 reason=reason)
        self.history.append(change)
        if len(self.history) > self.max_history:
            del self.history[:-self.max_history]
        return change

    # ── organs ──────────────────────────────────────────────────────────────
    def set_organ(self, organ: Organ, health: Health) -> None:
        with self._lock:
            self.organs[organ] = health

    def failing_organs(self) -> list[Organ]:
        return [o for o, h in self.organs.items() if h is not Health.AVAILABLE]

    # ── reading ─────────────────────────────────────────────────────────────
    def state(self, faculty: Faculty) -> FacultyState:
        return self.faculties[faculty]

    def impaired(self) -> list[Faculty]:
        """Faculties with nothing serving them. She still HAS them."""
        return [f for f, s in self.faculties.items() if s.health is Health.IMPAIRED]

    def degraded(self) -> list[Faculty]:
        return [f for f, s in self.faculties.items() if s.health is Health.DEGRADED]

    def devices(self) -> list[str]:
        seen: list[str] = []
        for state in self.faculties.values():
            for provider in state.providers:
                if provider.device not in seen:
                    seen.append(provider.device)
        return seen

    def describe(self) -> str:
        """What she would say about her own body."""
        parts = []
        for faculty in Faculty:
            state = self.faculties[faculty]
            if state.health is Health.IMPAIRED:
                parts.append(f"no {faculty.value}")
            elif state.health is Health.DEGRADED:
                parts.append(f"{faculty.value} through {state.provider} "
                             f"({state.quality:.0%})")
            else:
                parts.append(f"{faculty.value} through {state.provider}")
        failing = self.failing_organs()
        if failing:
            parts.append("organs down: " + ", ".join(o.value for o in failing))
        return "; ".join(parts)

    def as_dict(self) -> dict:
        return {
            "faculties": {f.value: s.as_dict() for f, s in self.faculties.items()},
            "organs": {o.value: h.value for o, h in self.organs.items()},
            "devices": self.devices(),
            "impaired": [f.value for f in self.impaired()],
            "degraded": [f.value for f in self.degraded()],
            "summary": self.describe(),
        }


_BODY: BodyState | None = None
_LOCK = threading.Lock()


def body() -> BodyState:
    global _BODY
    with _LOCK:
        if _BODY is None:
            _BODY = BodyState()
        return _BODY


def reset() -> None:
    global _BODY
    with _LOCK:
        _BODY = None
