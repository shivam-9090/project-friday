"""Incidents — a failure that has been named, blamed and recorded.

P0.4.3 of plan.exucation.md (storage), used from P0.4.1 (invariants).

An incident is what turns "Friday did not speak" into something actionable:

    Incident: INC-291
    Primary failure:      OUT-003  Bluetooth output route disappeared
    Responsible component: BluetoothAudioController.kt
    User impact:          valid turn had no audible output
    Fallback:             text displayed on phone
    Evidence:             tts.completed=true, audio_bytes=72921,
                          playback.started=false, device_present=false

The evidence list matters as much as the verdict. Law L2 says the analyser
produces causes and the model only phrases them — an incident carrying its
evidence is what makes that enforceable, because the model can be handed the
facts and told it may not add any.

This module deliberately stores in memory only. Postgres persistence is the
rest of P0.4.3; keeping the interface narrow now means adding a sink later
does not touch any of the call sites that raise incidents.
"""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from friday_core.observability.errors import FridayError


@dataclass
class Incident:
    """One classified failure, with the evidence that identified it."""

    incident_id: str
    trace_id: str | None
    primary_failure: FridayError
    detail: str = ""
    evidence: list[str] = field(default_factory=list)
    responsible_component: str = ""
    confidence: float = 1.0
    user_impact: str = ""
    fallback: str = ""
    created_at: float = field(default_factory=time.time)
    attributes: dict[str, Any] = field(default_factory=dict)

    @property
    def user_visible(self) -> bool:
        return self.primary_failure.user_visible

    def to_dict(self) -> dict[str, Any]:
        return {
            "incident_id": self.incident_id,
            "trace_id": self.trace_id,
            "code": self.primary_failure.code,
            "description": self.primary_failure.description,
            "detail": self.detail,
            "evidence": list(self.evidence),
            "responsible_component": (
                self.responsible_component or self.primary_failure.component),
            "confidence": self.confidence,
            "user_impact": self.user_impact,
            "fallback": self.fallback,
            "user_visible": self.user_visible,
            "created_at": self.created_at,
            "attributes": dict(self.attributes),
        }

    def summary(self) -> str:
        """One line, for logs and `friday doctor`."""
        component = self.responsible_component or self.primary_failure.component
        return (f"{self.incident_id} {self.primary_failure.code} "
                f"{self.primary_failure.description} — {component}")


class IncidentStore:
    """Bounded in-memory incident log.

    Bounded because this runs inside a long-lived process; an unbounded
    failure log is itself a failure mode.
    """

    def __init__(self, capacity: int = 500):
        self._capacity = capacity
        self._incidents: list[Incident] = []
        self._lock = threading.Lock()
        self._subscribers: list = []

    def raise_incident(
        self,
        primary_failure: FridayError,
        *,
        trace_id: str | None = None,
        detail: str = "",
        evidence: list[str] | None = None,
        responsible_component: str = "",
        confidence: float = 1.0,
        user_impact: str = "",
        fallback: str = "",
        **attributes: Any,
    ) -> Incident:
        incident = Incident(
            incident_id=f"INC-{uuid.uuid4().hex[:8]}",
            trace_id=trace_id,
            primary_failure=primary_failure,
            detail=detail,
            evidence=list(evidence or []),
            responsible_component=responsible_component,
            confidence=confidence,
            user_impact=user_impact,
            fallback=fallback,
            attributes=attributes,
        )
        with self._lock:
            self._incidents.append(incident)
            if len(self._incidents) > self._capacity:
                del self._incidents[: len(self._incidents) - self._capacity]
            subscribers = tuple(self._subscribers)
        for subscriber in subscribers:
            try:
                subscriber(incident)
            except Exception:  # noqa: BLE001 — a sink must never break a turn
                pass
        return incident

    def subscribe(self, fn) -> None:
        """For the eventual Postgres sink and the live dashboard."""
        with self._lock:
            self._subscribers.append(fn)

    def all(self, trace_id: str | None = None) -> list[Incident]:
        with self._lock:
            if trace_id is None:
                return list(self._incidents)
            return [i for i in self._incidents if i.trace_id == trace_id]

    def latest(self) -> Incident | None:
        with self._lock:
            return self._incidents[-1] if self._incidents else None

    def clear(self) -> None:
        with self._lock:
            self._incidents.clear()


_STORE = IncidentStore()


def store() -> IncidentStore:
    return _STORE
