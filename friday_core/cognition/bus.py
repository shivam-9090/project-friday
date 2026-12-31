"""Subsystems publish what happened. Nobody has to be told who is listening.

P2.3.2 of plan.exucation.md.

    Deliverable: subsystems publish/consume FCIR instead of ad-hoc calls or
    English.
    Acceptance: belief updates from the tool layer reach the ledger with no
    natural-language step.

The ad-hoc version of this is a direct call: the tool layer imports the belief
store and writes to it. That works until three subsystems want to know about
the same observation, at which point the tool layer imports three things and
has to be edited every time a fourth appears. The English version is worse —
it costs tokens, drops the fields that make a belief a belief, and needs a
model to read.

**Delivery is synchronous and in-process.** Not because asynchrony is hard,
but because a cognitive event that arrives after the turn it belongs to has
missed the point: the belief update from a tool call must be in the ledger
before the reply that cites it is generated. Redis fan-out belongs in front of
this, not inside it — the API process and the voice process are separate
machines' worth of separation and a different problem.

**A subscriber cannot break a publisher.** A handler that raises is recorded
and skipped. The alternative is that a broken dashboard listener stops a
belief from being recorded, which inverts the importance of the two.

**Every event is validated at the boundary.** Structure that is only checked
by convention becomes English again, one optional field at a time.
"""
from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

from friday_core.cognition.ir import Event, EventType, InvalidEvent, validate

#: How many events are kept for inspection. Bounded: this is a debugging
#: window, not a store — the episode store and the evidence graph are where
#: things are kept.
DEFAULT_HISTORY = 500


@dataclass
class Subscription:
    handler: Callable[[Event], None]
    #: Event types this cares about. Empty means all of them.
    types: frozenset = field(default_factory=frozenset)
    #: Entity prefix — "service." matches "service.redis". Dotted entities
    #: exist so a consumer can subscribe to a family without parsing English.
    prefix: str = ""
    name: str = ""
    delivered: int = 0
    failed: int = 0

    def wants(self, event: Event) -> bool:
        if self.types and event.type not in self.types:
            return False
        return not self.prefix or event.entity.startswith(self.prefix)


class CognitiveBus:
    """The in-process fan-out for FCIR events."""

    def __init__(self, history: int = DEFAULT_HISTORY):
        self._lock = threading.RLock()
        self._subscriptions: tuple[Subscription, ...] = ()
        self.history: deque[Event] = deque(maxlen=history)
        self.published = 0
        self.rejected = 0
        #: (subscriber name, error) for every handler that raised. Kept rather
        #: than logged and forgotten: a listener that silently stopped working
        #: is indistinguishable from one with nothing to do.
        self.errors: list[tuple[str, str]] = []

    # ── publishing ──────────────────────────────────────────────────────────
    def publish(self, event: Event) -> Event:
        """Validate, record, and hand to every interested subscriber.

        Raises InvalidEvent for a malformed event rather than dropping it.
        Structure checked only by convention becomes English again, one
        optional field at a time.
        """
        try:
            validate(event)
        except InvalidEvent:
            with self._lock:
                self.rejected += 1
            raise

        with self._lock:
            self.history.append(event)
            self.published += 1
            subscribers = self._subscriptions

        for subscription in subscribers:
            if not subscription.wants(event):
                continue
            try:
                subscription.handler(event)
                subscription.delivered += 1
            except Exception as exc:  # noqa: BLE001
                # A broken dashboard listener must not stop a belief from
                # being recorded. That would invert the importance of the two.
                subscription.failed += 1
                with self._lock:
                    self.errors.append((subscription.name or "anonymous",
                                        f"{type(exc).__name__}: {exc}"))
        return event

    def publish_all(self, events) -> list[Event]:
        return [self.publish(e) for e in events or []]

    # ── subscribing ─────────────────────────────────────────────────────────
    def subscribe(self, handler, *, types=(), prefix: str = "",
                  name: str = "") -> Callable[[], None]:
        """Listen. Returns an unsubscribe callable.

        `types` and `prefix` are filters rather than the subscriber's own `if`
        statements, so the bus can answer "who cares about service.redis?"
        without running anybody's code.
        """
        wanted = frozenset(
            t if isinstance(t, EventType) else EventType(t) for t in types or ())
        subscription = Subscription(handler=handler, types=wanted,
                                    prefix=prefix, name=name)
        with self._lock:
            self._subscriptions = self._subscriptions + (subscription,)

        def _off() -> None:
            with self._lock:
                self._subscriptions = tuple(
                    s for s in self._subscriptions if s is not subscription)

        return _off

    def subscribers(self) -> list[Subscription]:
        return list(self._subscriptions)

    def listeners_for(self, event: Event) -> list[str]:
        """Who would receive this. Answerable without invoking anyone — "why
        did nothing happen?" is otherwise unanswerable."""
        return [s.name or "anonymous" for s in self._subscriptions
                if s.wants(event)]

    # ── reading ─────────────────────────────────────────────────────────────
    def recent(self, *, types=(), prefix: str = "", limit: int = 50) -> list[Event]:
        wanted = frozenset(
            t if isinstance(t, EventType) else EventType(t) for t in types or ())
        with self._lock:
            events = list(self.history)
        matched = [e for e in events
                   if (not wanted or e.type in wanted)
                   and (not prefix or e.entity.startswith(prefix))]
        return matched[-limit:]

    def chain(self, event_id: str) -> list[Event]:
        """The causal chain ending at `event_id`, oldest first.

        `caused_by` turns a stream into a chain, and this is what reads it —
        "what led to this?" being the question a stream of events is otherwise
        bad at answering.
        """
        with self._lock:
            by_id = {e.id: e for e in self.history}
        chain: list[Event] = []
        seen: set[str] = set()
        current = by_id.get(event_id)
        while current is not None and current.id not in seen:
            seen.add(current.id)
            chain.append(current)
            current = by_id.get(current.caused_by) if current.caused_by else None
        return list(reversed(chain))

    def stats(self) -> dict:
        with self._lock:
            return {"published": self.published, "rejected": self.rejected,
                    "subscribers": len(self._subscriptions),
                    "handler_errors": len(self.errors),
                    "history": len(self.history)}


# ── the process-wide bus ────────────────────────────────────────────────────
_BUS: CognitiveBus | None = None
_LOCK = threading.Lock()


def bus() -> CognitiveBus:
    global _BUS
    with _LOCK:
        if _BUS is None:
            _BUS = CognitiveBus()
        return _BUS


def reset() -> None:
    global _BUS
    with _LOCK:
        _BUS = None


def publish(event: Event) -> Event:
    return bus().publish(event)


def subscribe(handler, **kw):
    return bus().subscribe(handler, **kw)
