"""Shared span store — making traces visible across process boundaries.

The remaining half of P0.4.3 in plan.exucation.md.

Spans were held in a per-process ring, which is fine until you notice that
`run_backend.sh` starts TWO processes:

    uvicorn apps.api.main:app     the control plane, and the trace viewer
    python server.py             the desktop voice loop

So every voice turn was recorded in a collector the viewer could not read,
and `/api/traces` returned an empty list while the assistant was busily
tracing away next door. A black box only one process can open is not a black
box.

**Why Redis and not Postgres.** Spans are recent-window data by nature — the
in-process collector is already a bounded ring, `friday doctor` looks at the
last 100 turns, and the viewer shows what happened just now. A capped Redis
list matches those semantics exactly, needs no migration, and both processes
already hold a Redis connection. Incidents are the durable half and belong in
Postgres eventually; they are written here too so the viewer is complete, and
moving them is a change of sink, not of call sites.

**Failure is not an option this layer is allowed to take.** If Redis is down,
every function here degrades to the local collector and says nothing. Losing
observability is bad; taking down a voice turn because the observability
layer could not reach Redis would be absurd.
"""
from __future__ import annotations

import json
import threading
from typing import Any

from friday_core.observability.incidents import Incident, store as incident_store
from friday_core.observability.spans import Span, SpanStatus, collector

SPAN_KEY = "friday:obs:spans"
INCIDENT_KEY = "friday:obs:incidents"

# How many spans the shared window holds. A busy turn produces ~8 spans, so
# this is roughly the last 600 turns — comfortably more than `friday doctor`
# or the viewer ever look at, and bounded so a long-running Redis does not
# accumulate them forever.
MAX_SPANS = 5000
MAX_INCIDENTS = 500

# Distinguishes "no client given, go find one" from "explicitly no client".
_AUTO = object()


def _redis():
    """A synchronous Redis client, or None.

    Synchronous on purpose: this is called from span-close callbacks that run
    on ordinary worker threads (the voice loop, TTS workers), where there is
    no event loop to await on.

    Refuses to auto-connect under pytest. This is not paranoia: test spans with
    fixture ids like "tr_1" were found sitting in the production span store,
    and earlier in this project's history test strings from a mocked
    orchestrator reached the user's real chat window through a shared Redis.
    A test that wants a sink passes one explicitly.
    """
    import os

    if os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    try:
        import redis

        from friday_core.config import settings

        return redis.from_url(settings.redis.url, decode_responses=True,
                              socket_connect_timeout=2, socket_timeout=2)
    except Exception:  # noqa: BLE001
        return None


class RedisSpanSink:
    """Publishes finished spans and incidents so other processes can read them."""

    def __init__(self, client=_AUTO, span_key: str = SPAN_KEY,
                 incident_key: str = INCIDENT_KEY,
                 max_spans: int = MAX_SPANS, max_incidents: int = MAX_INCIDENTS):
        # `client` omitted means auto-detect; an explicit None means "no
        # client", which is a thing a caller genuinely needs to be able to say.
        # Treating None as "go find one" made it impossible to construct a
        # deliberately unavailable sink on a machine where Redis is running.
        self._client = _redis() if client is _AUTO else client
        self._span_key = span_key
        self._incident_key = incident_key
        self._max_spans = max_spans
        self._max_incidents = max_incidents
        self._lock = threading.Lock()
        self._failed = False          # after a failure, stop trying every span

    @property
    def available(self) -> bool:
        return self._client is not None and not self._failed

    def record_span(self, span: Span) -> None:
        if not self.available:
            return
        self._push(self._span_key, span.to_dict(), self._max_spans)

    def record_incident(self, incident: Incident) -> None:
        if not self.available:
            return
        self._push(self._incident_key, incident.to_dict(), self._max_incidents)

    def _push(self, key: str, payload: dict, cap: int) -> None:
        try:
            with self._lock:
                pipe = self._client.pipeline()
                pipe.rpush(key, json.dumps(payload, default=str))
                pipe.ltrim(key, -cap, -1)
                pipe.execute()
        except Exception:  # noqa: BLE001
            # One failure is enough to stop trying. Retrying per span turns a
            # Redis outage into a per-span timeout on the voice path, which
            # would make observability the slowest part of a turn.
            self._failed = True

    # ── reading ─────────────────────────────────────────────────────────────
    def spans(self, trace_id: str | None = None, limit: int = MAX_SPANS) -> list[Span]:
        if not self.available:
            return []
        try:
            raw = self._client.lrange(self._span_key, -limit, -1)
        except Exception:  # noqa: BLE001
            self._failed = True
            return []
        out: list[Span] = []
        for item in raw:
            span = _span_from_dict(item)
            if span is None:
                continue
            if trace_id is None or span.trace_id == trace_id:
                out.append(span)
        return out

    def incidents(self, trace_id: str | None = None) -> list[dict[str, Any]]:
        if not self.available:
            return []
        try:
            raw = self._client.lrange(self._incident_key, -self._max_incidents, -1)
        except Exception:  # noqa: BLE001
            self._failed = True
            return []
        out = []
        for item in raw:
            try:
                payload = json.loads(item)
            except Exception:  # noqa: BLE001
                continue
            if trace_id is None or payload.get("trace_id") == trace_id:
                out.append(payload)
        return out

    def clear(self) -> None:
        if not self.available:
            return
        try:
            self._client.delete(self._span_key, self._incident_key)
        except Exception:  # noqa: BLE001
            self._failed = True


def _span_from_dict(item: str) -> Span | None:
    """Rebuild enough of a Span for analysis and display.

    Deliberately partial: start/end times are not carried across the boundary
    because durations are already computed, and reconstructing monotonic clock
    values from another process would produce numbers that look real and are
    not. `duration_ms` is set directly instead.
    """
    from friday_core.observability.errors import FridayError

    try:
        payload = json.loads(item)
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(payload, dict) or not payload.get("trace_id"):
        return None

    duration = payload.get("duration_ms")
    span = Span(
        name=payload.get("name", "?"),
        span_id=payload.get("span_id", ""),
        trace_id=payload["trace_id"],
        parent_span_id=payload.get("parent_span_id"),
        start_ns=0,
        end_ns=int((duration or 0) * 1e6),
        status=payload.get("status", SpanStatus.UNSET),
        error=(FridayError.by_code(payload["error_code"])
               if payload.get("error_code") else None),
        error_detail=payload.get("error_detail") or "",
        attributes=payload.get("attributes") or {},
    )
    span.ended_at = float(payload.get("ended_at") or 0.0)
    span.component = payload.get("component", "")
    span.module = payload.get("module", "")
    span.function = payload.get("function", "")
    # Ordering within a trace comes from insertion order in the list, which is
    # the order the spans actually closed.
    return span


_SINK: RedisSpanSink | None = None
_INSTALLED = False


def sink() -> RedisSpanSink:
    global _SINK
    if _SINK is None:
        _SINK = RedisSpanSink()
    return _SINK


def install() -> bool:
    """Start publishing this process's spans and incidents to the shared store.

    Returns whether the sink is actually available, so a caller can log the
    truth rather than assuming it worked.
    """
    global _INSTALLED
    if _INSTALLED:
        return sink().available
    active = sink()
    collector().subscribe(active.record_span)
    incident_store().subscribe(active.record_incident)
    _INSTALLED = True
    return active.available


def shared_spans(trace_id: str | None = None) -> list[Span]:
    """Every span this machine has recorded, from any process.

    Falls back to the local collector when the shared store is unreachable, so
    a single-process setup and a Redis outage both still show something.
    """
    active = sink()
    if active.available:
        found = active.spans(trace_id)
        if found:
            return found
    return collector().spans(trace_id)


def shared_incidents(trace_id: str | None = None) -> list[dict[str, Any]]:
    active = sink()
    if active.available:
        found = active.incidents(trace_id)
        if found:
            return found
    return [i.to_dict() for i in incident_store().all(trace_id)]
