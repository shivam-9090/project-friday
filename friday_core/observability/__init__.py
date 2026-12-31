"""FRIDAY Black Box — observability and causal debugging.

Phase 0 of plan.exucation.md. The purpose of this package is one law:

    No FRIDAY operation may fail mysteriously. Every accepted operation must
    terminate in verified success, explicit cancellation, degraded fallback,
    or a classified failure with a traceable causal chain back to the
    responsible component and build.

This exists because reconstructing causality by hand does not work. Four real
incidents motivated it, all on 2026-08-09:

  * A tool call that WAS made was reported as "never called", because the API
    process's print() output is block-buffered when redirected and its logbook
    was not wired to the same file. The wrong conclusion was stated with
    confidence before a flushed diagnostic revealed the truth.
  * Every voice turn blamed Kokoro for "no playable audio" when the real cause
    was three layers upstream: a reasoning model spending its whole token
    budget before emitting any content, so the stream was never fed.
  * Removing that false error silently removed the only trigger for the
    batch-retry that actually speaks, producing total silence on some turns.
    Shipped undetected, because nothing asserted that an accepted turn must
    end in speech.
  * Replies degraded from ~9s to 50s+ while startup logged "brain resident in
    vram" — an unconditional claim that happened to be false.

Design note: this is a small in-house implementation rather than the
OpenTelemetry SDK (which is present transitively). The span shape is kept
OTel-compatible so an OTLP exporter can be added without changing call sites,
but the semantics FRIDAY needs — an error taxonomy, terminal-state invariants,
and deterministic causal analysis — are not things OTel models for us.
"""
from __future__ import annotations

from friday_core.observability.context import (
    TraceContext,
    adopt,
    bind,
    current,
    current_or_new,
    new_trace,
    start_trace,
)
from friday_core.observability.incidents import Incident, store as incident_store
from friday_core.observability.invariants import checker, install

__all__ = [
    "Incident",
    "TraceContext",
    "checker",
    "incident_store",
    "install",
    "adopt",
    "bind",
    "current",
    "current_or_new",
    "new_trace",
    "start_trace",
]
