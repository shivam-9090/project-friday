"""Spans — the timed, causal record of what a turn actually did.

P0.3.1 of plan.exucation.md, implementing `friday-black-boc.md` §2 and §3.

One turn becomes a tree:

    trace: turn_391
    ├─ audio.capture      0-1834ms  OK
    ├─ stt.transcribe          238ms  OK
    ├─ llm.generate            481ms  OK
    ├─ tool.system_gpu_status   19ms  OK
    ├─ tts.synthesize          118ms  OK
    └─ audio.playback              -  ERROR OUT-003

Two design choices worth stating.

**Spans go to a collector, never to stdout.** The Incident A failure — a tool
call that had definitely happened being reported as "never called" — was
caused by `print()` being block-buffered when the process's output is
redirected to a file. Anything that debugging depends on must not travel by a
channel that silently withholds it.

**Every span records the code that produced it** (`friday-black-boc.md` §3):
module, function, git commit, build id, config hash, model, host. When
something breaks you are then already looking at the right file, rather than
starting an archaeological expedition through 26,000 lines.

The shape is OpenTelemetry-compatible on purpose so an OTLP exporter can be
added later without touching call sites, but the semantics FRIDAY needs — an
error taxonomy, terminal-state invariants, deterministic causal analysis — are
not things OTel models for us, so the core is our own.
"""
from __future__ import annotations

import functools
import inspect
import os
import socket
import subprocess
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from friday_core.observability.context import TraceContext, current, current_or_new
from friday_core.observability.errors import FridayError, FridayFailure

# ── build identity, resolved once ───────────────────────────────────────────


@functools.lru_cache(maxsize=1)
def _build_info() -> dict[str, str]:
    """Who is running, from which code. Cached — this must never cost anything
    on the hot path, and it cannot change within a process."""
    commit = os.environ.get("FRIDAY_GIT_COMMIT", "")
    if not commit:
        try:
            commit = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True, text=True, timeout=2,
                cwd=os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
            ).stdout.strip()
        except Exception:  # noqa: BLE001 — never let build detection break a turn
            commit = "unknown"
    return {
        "git_commit": commit or "unknown",
        "build_id": os.environ.get("FRIDAY_BUILD_ID", "dev"),
        "host": socket.gethostname(),
        "service": os.environ.get("FRIDAY_SERVICE", "friday"),
    }


class SpanStatus(str):
    OK = "ok"
    ERROR = "error"
    CANCELLED = "cancelled"
    UNSET = "unset"


@dataclass
class Span:
    """One timed operation."""

    name: str
    span_id: str
    trace_id: str
    parent_span_id: str | None
    start_ns: int
    end_ns: int | None = None
    # Wall clock, set when the span closes. start_ns/end_ns are MONOTONIC and
    # therefore meaningless outside the process that produced them — ordering
    # spans from another process by them silently sorted every remote trace
    # into the same position.
    ended_at: float = 0.0
    status: str = SpanStatus.UNSET
    error: FridayError | None = None
    error_detail: str = ""
    attributes: dict[str, Any] = field(default_factory=dict)
    events: list[tuple[int, str, dict[str, Any]]] = field(default_factory=list)
    # Code attribution (friday-black-boc.md §3)
    component: str = ""
    module: str = ""
    function: str = ""

    @property
    def duration_ms(self) -> float | None:
        if self.end_ns is None:
            return None
        return (self.end_ns - self.start_ns) / 1e6

    @property
    def failed(self) -> bool:
        return self.status == SpanStatus.ERROR

    def set(self, **attributes: Any) -> "Span":
        self.attributes.update(attributes)
        return self

    def event(self, name: str, **attributes: Any) -> "Span":
        self.events.append((time.monotonic_ns(), name, attributes))
        return self

    def to_dict(self) -> dict[str, Any]:
        info = _build_info()
        return {
            "name": self.name,
            "span_id": self.span_id,
            "ended_at": self.ended_at,
            "trace_id": self.trace_id,
            "parent_span_id": self.parent_span_id,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "error_code": self.error.code if self.error else None,
            "error_detail": self.error_detail or None,
            "attributes": dict(self.attributes),
            "component": self.component,
            "module": self.module,
            "function": self.function,
            **info,
        }


class SpanCollector:
    """Holds finished spans. Deliberately dumb.

    The real backend (Postgres for incidents, optionally OTLP for traces)
    comes in P0.4.3/P0.6.1. Until then this is an in-memory ring so the tests
    and the trace viewer have something to read, and so a long-running process
    cannot leak unboundedly.
    """

    def __init__(self, capacity: int = 5000):
        self._capacity = capacity
        self._spans: list[Span] = []
        self._lock = threading.Lock()
        self._subscribers: list[Callable[[Span], None]] = []

    def record(self, span: Span) -> None:
        with self._lock:
            self._spans.append(span)
            if len(self._spans) > self._capacity:
                del self._spans[: len(self._spans) - self._capacity]
            subscribers = tuple(self._subscribers)
        for subscriber in subscribers:
            try:
                subscriber(span)
            except Exception:  # noqa: BLE001 — a bad subscriber must not break a turn
                pass

    def subscribe(self, fn: Callable[[Span], None]) -> None:
        """Used by the invariant checker (P0.4.1) to watch spans live."""
        with self._lock:
            self._subscribers.append(fn)

    def spans(self, trace_id: str | None = None) -> list[Span]:
        with self._lock:
            if trace_id is None:
                return list(self._spans)
            return [s for s in self._spans if s.trace_id == trace_id]

    def clear(self) -> None:
        with self._lock:
            self._spans.clear()


_COLLECTOR = SpanCollector()


def collector() -> SpanCollector:
    return _COLLECTOR


# ── the API call sites use ──────────────────────────────────────────────────

# Tracks the innermost open span per-thread/task so nesting works without the
# caller passing parents around. Same reasoning as TraceContext.
import contextvars  # noqa: E402  (kept next to its use for readability)

_CURRENT_SPAN: contextvars.ContextVar["Span | None"] = contextvars.ContextVar(
    "friday_current_span", default=None
)


def current_span() -> Span | None:
    return _CURRENT_SPAN.get()


@contextmanager
def span(name: str, *, component: str = "", **attributes: Any) -> Iterator[Span]:
    """Time an operation and record how it ended.

        with span("stt.transcribe", component="stt") as s:
            text = engine.transcribe(audio)
            s.set(chars=len(text))

    Ends OK unless something raises. A `FridayFailure` carries its own code; any
    other exception is recorded as an unclassified failure, which is itself a
    signal — an unclassified error means a code is missing from the taxonomy.

    Exceptions propagate. This is instrumentation, not error handling.
    """
    ctx: TraceContext = current_or_new()
    parent = current_span()
    sp = Span(
        name=name,
        span_id=f"sp_{uuid.uuid4().hex[:12]}",
        trace_id=ctx.trace_id,
        parent_span_id=parent.span_id if parent else ctx.parent_span_id,
        start_ns=time.monotonic_ns(),
        attributes=dict(attributes),
        component=component or name.split(".", 1)[0],
    )

    # Code attribution: the caller's frame, not ours.
    try:
        frame = inspect.currentframe()
        caller = frame.f_back.f_back if frame and frame.f_back else None  # +1 for @contextmanager
        if caller:
            sp.module = caller.f_globals.get("__name__", "")
            sp.function = caller.f_code.co_name
    except Exception:  # noqa: BLE001
        pass

    token = _CURRENT_SPAN.set(sp)
    try:
        yield sp
    except FridayFailure as exc:
        sp.status = SpanStatus.ERROR
        sp.error = exc.error
        sp.error_detail = exc.detail
        sp.attributes.update(exc.context)
        raise
    except BaseException as exc:  # noqa: BLE001
        sp.status = SpanStatus.ERROR
        sp.error = FridayError.GEN_001
        sp.error_detail = f"{type(exc).__name__}: {exc}"
        raise
    else:
        if sp.status == SpanStatus.UNSET:
            sp.status = SpanStatus.OK
    finally:
        sp.end_ns = time.monotonic_ns()
        sp.ended_at = time.time()
        _CURRENT_SPAN.reset(token)
        _COLLECTOR.record(sp)


def fail(error: FridayError, detail: str = "", **context: Any) -> None:
    """Mark the current span failed WITHOUT raising.

    For failures that are handled — a degraded fallback, a rejected utterance —
    where the operation continues but the trace must still record that
    something went wrong. Without this, handled failures are invisible, which
    is how a turn can "succeed" while the user hears nothing.
    """
    sp = current_span()
    if sp is None:
        return
    sp.status = SpanStatus.ERROR
    sp.error = error
    sp.error_detail = detail
    sp.attributes.update(context)


def cancelled(detail: str = "") -> None:
    """Mark the current span cancelled — a legitimate terminal state (L1),
    distinct from both success and failure. Barge-in produces these."""
    sp = current_span()
    if sp is None:
        return
    sp.status = SpanStatus.CANCELLED
    sp.error_detail = detail


def trace_summary(trace_id: str) -> dict[str, Any]:
    """Everything known about one trace, for the analyser and the viewer."""
    spans = sorted(_COLLECTOR.spans(trace_id), key=lambda s: s.start_ns)
    failures = [s.error for s in spans if s.failed and s.error]
    from friday_core.observability.errors import root_cause

    return {
        "trace_id": trace_id,
        "span_count": len(spans),
        "total_ms": (
            (max(s.end_ns or s.start_ns for s in spans) - min(s.start_ns for s in spans)) / 1e6
            if spans else 0.0
        ),
        "failed": bool(failures),
        "root_cause": root_cause(failures),
        "spans": [s.to_dict() for s in spans],
    }
