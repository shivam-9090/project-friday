"""Trace context — the identity a single operation carries everywhere it goes.

P0.1.1 of plan.exucation.md.

One `trace_id` follows a turn from microphone capture, through STT, the brain,
the kernel, tool execution, TTS and playback — across process boundaries and
across devices. Components read it from ambient context rather than receiving
it as an argument, because threading a parameter through several thousand
lines of existing call sites is exactly the kind of change that never lands.

`contextvars` gives async tasks automatic inheritance. Threads do NOT inherit
it (that is a property of contextvars, not an oversight), so a thread that
should stay on the same trace must `adopt()` explicitly — see the note there.
The desktop voice loop, the barge monitor and the TTS workers are all threads,
so this matters in practice.
"""
from __future__ import annotations

import contextvars
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any, Iterator

# The ambient slot. Deliberately private: everything goes through the helpers
# below so that "who is the current trace" has exactly one implementation.
_CURRENT: contextvars.ContextVar["TraceContext | None"] = contextvars.ContextVar(
    "friday_trace_context", default=None
)


def _new_id(prefix: str) -> str:
    """Short, human-quotable id. Long enough to not collide in a lifetime of
    turns, short enough to read aloud in a bug report."""
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


@dataclass(frozen=True)
class TraceContext:
    """Identity of one operation, propagated across every component.

    Frozen because a trace context is a fact about an operation, not a mutable
    scratchpad. Narrowing it (adding a turn_id once the turn exists) produces a
    NEW context via `bind()`, which keeps the parent intact for anything still
    running under it.
    """

    trace_id: str
    session_id: str | None = None
    turn_id: str | None = None
    conversation_id: str | None = None
    device_id: str | None = None
    # Set by the span emitter so a child span in another process links to the
    # span that caused it rather than to the trace root.
    parent_span_id: str | None = None
    # Free-form propagated attributes (e.g. source="pc", mode="voice").
    baggage: dict[str, Any] = field(default_factory=dict)

    # ── serialisation across a process/device boundary ──────────────────────
    def to_dict(self) -> dict[str, Any]:
        """Wire format. Keys are flat and stable — they end up inside
        WebSocket envelopes, Redis event payloads and Android intents, all of
        which outlive any single version of this class."""
        out: dict[str, Any] = {"trace_id": self.trace_id}
        for name in ("session_id", "turn_id", "conversation_id", "device_id",
                     "parent_span_id"):
            value = getattr(self, name)
            if value:
                out[name] = value
        if self.baggage:
            out["baggage"] = dict(self.baggage)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "TraceContext | None":
        """Rebuild from the wire. Returns None for anything unusable rather
        than inventing a trace_id — a fabricated id would silently split one
        causal chain into two, which is worse than admitting the link is lost.
        """
        if not isinstance(data, dict):
            return None
        trace_id = data.get("trace_id")
        if not trace_id or not isinstance(trace_id, str):
            return None
        baggage = data.get("baggage")
        return cls(
            trace_id=trace_id,
            session_id=data.get("session_id"),
            turn_id=data.get("turn_id"),
            conversation_id=data.get("conversation_id"),
            device_id=data.get("device_id"),
            parent_span_id=data.get("parent_span_id"),
            baggage=dict(baggage) if isinstance(baggage, dict) else {},
        )

    def child(self, **overrides: Any) -> "TraceContext":
        """A narrowed copy — same trace, more detail."""
        baggage = overrides.pop("baggage", None)
        ctx = replace(self, **overrides)
        if baggage:
            ctx = replace(ctx, baggage={**self.baggage, **baggage})
        return ctx

    def __str__(self) -> str:  # pragma: no cover - debugging convenience
        bits = [self.trace_id]
        if self.turn_id:
            bits.append(f"turn={self.turn_id}")
        if self.device_id:
            bits.append(f"dev={self.device_id}")
        return " ".join(bits)


# ── ambient access ──────────────────────────────────────────────────────────

def current() -> TraceContext | None:
    """The trace this code is running under, or None outside any trace."""
    return _CURRENT.get()


def new_trace(**fields: Any) -> TraceContext:
    """A fresh root context. Does NOT install it — see `start_trace`."""
    return TraceContext(trace_id=_new_id("tr"), **fields)


def current_or_new(**fields: Any) -> TraceContext:
    """The ambient context if one exists, otherwise a fresh root.

    For entry points that may be called either inside an existing operation or
    standalone (a tool invoked from a turn, or from a test).
    """
    return current() or new_trace(**fields)


@contextmanager
def start_trace(ctx: TraceContext | None = None, **fields: Any) -> Iterator[TraceContext]:
    """Begin a new root trace for the duration of the block.

        with start_trace(device_id="office-pc") as ctx:
            ...   # everything in here, including async tasks, sees ctx
    """
    ctx = ctx or new_trace(**fields)
    token = _CURRENT.set(ctx)
    try:
        yield ctx
    finally:
        _CURRENT.reset(token)


@contextmanager
def bind(**overrides: Any) -> Iterator[TraceContext]:
    """Narrow the ambient context for the duration of the block.

    Used when detail arrives mid-operation — a turn_id once the utterance is
    committed, a device_id once the audio route is known. If there is no
    ambient trace, one is created, so instrumentation never crashes a caller
    just because it happened to be reached outside a trace.
    """
    base = current()
    ctx = base.child(**overrides) if base else new_trace(**overrides)
    token = _CURRENT.set(ctx)
    try:
        yield ctx
    finally:
        _CURRENT.reset(token)


@contextmanager
def adopt(ctx: TraceContext | None) -> Iterator[TraceContext | None]:
    """Install a context captured elsewhere — for threads and callbacks.

    `contextvars` propagate into async tasks automatically but NOT into
    `threading.Thread` targets, which start with a fresh copy of the context at
    thread-creation time in some paths and an empty one in others. FRIDAY's
    voice path is full of threads (the barge monitor, both TTS worker threads,
    the background learner), so a thread that must stay on the caller's trace
    captures `current()` at spawn time and adopts it inside the thread:

        ctx = current()
        threading.Thread(target=lambda: _work(ctx)).start()

        def _work(ctx):
            with adopt(ctx):
                ...

    Accepts None so callers need no branch when there is no active trace.
    """
    if ctx is None:
        yield None
        return
    token = _CURRENT.set(ctx)
    try:
        yield ctx
    finally:
        _CURRENT.reset(token)
