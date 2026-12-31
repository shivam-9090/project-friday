"""P0.4.3 (second half) — spans visible across process boundaries.

The problem this solves, exactly as observed:

    run_backend.sh starts uvicorn (the control plane and the trace viewer)
    AND server.py (the desktop voice loop) as SEPARATE processes. Every voice
    turn was recorded in a collector the viewer could not read, so
    /api/traces returned [] while the assistant was tracing away next door.

A black box only one process can open is not a black box.

The other half of these tests is degradation. Losing observability is bad;
taking down a voice turn because the observability layer could not reach
Redis would be absurd.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT))

from friday_core.observability import start_trace  # noqa: E402
from friday_core.observability.errors import FridayError  # noqa: E402
from friday_core.observability.incidents import Incident  # noqa: E402
from friday_core.observability.sink import (  # noqa: E402
    RedisSpanSink,
    _span_from_dict,
    shared_incidents,
    shared_spans,
)
from friday_core.observability.spans import (  # noqa: E402
    Span, SpanStatus, collector, fail, span)


class _FakeRedis:
    """Enough Redis for a capped list. Shared by two sinks to stand in for
    two processes talking to one server."""

    def __init__(self):
        self.data: dict[str, list[str]] = {}
        self.fail = False

    def pipeline(self):
        return _FakePipeline(self)

    def lrange(self, key, start, end):
        if self.fail:
            raise ConnectionError("redis down")
        items = self.data.get(key, [])
        if end == -1:
            return items[start:] if start < 0 else items[start:]
        return items[start:end + 1]

    def delete(self, *keys):
        for key in keys:
            self.data.pop(key, None)


class _FakePipeline:
    def __init__(self, redis):
        self.redis = redis
        self.ops = []

    def rpush(self, key, value):
        self.ops.append(("rpush", key, value))
        return self

    def ltrim(self, key, start, end):
        self.ops.append(("ltrim", key, start, end))
        return self

    def execute(self):
        if self.redis.fail:
            raise ConnectionError("redis down")
        for op in self.ops:
            if op[0] == "rpush":
                self.redis.data.setdefault(op[1], []).append(op[2])
            elif op[0] == "ltrim":
                items = self.redis.data.get(op[1], [])
                self.redis.data[op[1]] = items[op[2]:] if op[2] < 0 else items
        self.ops = []


@pytest.fixture(autouse=True)
def _clean():
    collector().clear()
    yield
    collector().clear()


def _span(name="voice.turn", trace="tr_1", **attrs) -> Span:
    s = Span(name=name, span_id="sp_" + name, trace_id=trace,
             parent_span_id=None, start_ns=0, end_ns=2_000_000,
             status=SpanStatus.OK, attributes=attrs)
    s.component, s.module, s.function = "assistant", "friday.assistant", "tick"
    return s


# ── THE cross-process case ──────────────────────────────────────────────────

def test_a_span_written_by_one_process_is_readable_by_another():
    """Two sinks, one Redis — the voice loop and the viewer."""
    redis = _FakeRedis()
    voice_process = RedisSpanSink(client=redis)
    api_process = RedisSpanSink(client=redis)

    voice_process.record_span(_span(outcome="spoken"))

    seen = api_process.spans()
    assert [s.name for s in seen] == ["voice.turn"]
    assert seen[0].attributes["outcome"] == "spoken"


def test_a_whole_turn_survives_the_boundary_with_its_failure_intact():
    """The viewer must be able to diagnose a turn it did not witness."""
    redis = _FakeRedis()
    voice_process = RedisSpanSink(client=redis)

    for s in (_span("voice.turn", outcome="silent_failure"),
              _span("llm.generate")):
        pass
    failing = _span("llm.generate")
    failing.status = SpanStatus.ERROR
    failing.error = FridayError.LLM_004
    failing.error_detail = "num_predict=110 exhausted"
    voice_process.record_span(_span("voice.turn", outcome="silent_failure"))
    voice_process.record_span(failing)

    from friday_core.observability.analyzer import analyze
    spans = RedisSpanSink(client=redis).spans("tr_1")
    diagnosis = analyze("tr_1", spans=spans, incidents=[])

    assert diagnosis.primary_failure is FridayError.LLM_004
    assert "num_predict" in diagnosis.detail


def test_spans_can_be_filtered_by_trace():
    redis = _FakeRedis()
    sink = RedisSpanSink(client=redis)
    sink.record_span(_span(trace="tr_a"))
    sink.record_span(_span(trace="tr_b"))

    assert len(sink.spans("tr_a")) == 1


def test_code_attribution_survives_the_boundary():
    """"Where do I look" is most of the value and must not be lost in transit."""
    redis = _FakeRedis()
    RedisSpanSink(client=redis).record_span(_span())

    restored = RedisSpanSink(client=redis).spans()[0]

    assert restored.module == "friday.assistant"
    assert restored.function == "tick"


def test_incidents_cross_the_boundary_too():
    """The silent-turn class produces no span error — only an incident. If
    incidents stayed local the viewer would show a clean trace for a failed
    turn."""
    redis = _FakeRedis()
    writer = RedisSpanSink(client=redis)
    writer.record_incident(Incident(
        incident_id="INC-1", trace_id="tr_1",
        primary_failure=FridayError.OUT_004,
        evidence=["had_speech_text=True", "audio_delivered=False"]))

    found = RedisSpanSink(client=redis).incidents("tr_1")

    assert found[0]["code"] == "OUT-004"
    assert "audio_delivered=False" in found[0]["evidence"]


# ── the window is bounded ───────────────────────────────────────────────────

def test_the_shared_window_is_capped():
    """A long-running Redis must not accumulate spans forever."""
    redis = _FakeRedis()
    sink = RedisSpanSink(client=redis, max_spans=10)

    for i in range(50):
        sink.record_span(_span(name=f"s{i}"))

    assert len(sink.spans()) == 10


# ── degradation ─────────────────────────────────────────────────────────────

def test_a_redis_outage_never_raises_into_the_turn():
    redis = _FakeRedis()
    redis.fail = True
    sink = RedisSpanSink(client=redis)

    sink.record_span(_span())        # must not raise
    assert sink.spans() == []


def test_one_failure_stops_further_attempts():
    """Retrying per span turns a Redis outage into a per-span timeout on the
    voice path — observability must never become the slowest part of a turn."""
    redis = _FakeRedis()
    redis.fail = True
    sink = RedisSpanSink(client=redis)

    sink.record_span(_span())
    assert sink.available is False

    redis.fail = False               # even once Redis recovers within this run
    sink.record_span(_span())
    assert redis.data == {}, "kept trying after a failure"


def test_no_redis_at_all_is_simply_unavailable():
    sink = RedisSpanSink(client=None)

    sink.record_span(_span())        # must not raise
    assert sink.available is False
    assert sink.spans() == []


def test_reads_fall_back_to_the_local_collector():
    """A single-process setup, and a Redis outage, must both still show
    something rather than an empty screen."""
    with start_trace() as ctx:
        with span("voice.turn", component="assistant") as t:
            t.set(outcome="spoken")

    found = shared_spans(ctx.trace_id)

    assert [s.name for s in found] == ["voice.turn"]


def test_incident_reads_fall_back_too():
    from friday_core.observability.incidents import store as incident_store

    incident_store().clear()
    incident_store().raise_incident(FridayError.OUT_004, trace_id="tr_local")

    assert shared_incidents("tr_local")[0]["code"] == "OUT-004"
    incident_store().clear()


# ── deserialisation ─────────────────────────────────────────────────────────

def test_malformed_entries_are_skipped_not_fatal():
    redis = _FakeRedis()
    redis.data["friday:obs:spans"] = ["not json", "{}", json.dumps({"name": "x"})]

    assert RedisSpanSink(client=redis).spans() == []


def test_an_unknown_error_code_degrades_rather_than_crashing():
    """A newer process must be able to publish to an older reader."""
    restored = _span_from_dict(json.dumps({
        "trace_id": "tr_1", "name": "x", "error_code": "ZZZ-999",
        "status": "error"}))

    assert restored is not None
    assert restored.error is FridayError.GEN_001


def test_duration_is_carried_rather_than_reconstructed():
    """Rebuilding monotonic clock values from another process would produce
    numbers that look real and are not."""
    restored = _span_from_dict(json.dumps({
        "trace_id": "tr_1", "name": "x", "duration_ms": 1234.5}))

    assert restored.duration_ms == pytest.approx(1234.5, abs=1)


# ── wiring ──────────────────────────────────────────────────────────────────

def test_the_voice_loop_installs_the_sink():
    source = (ROOT / "backend" / "friday" / "assistant.py").read_text()

    assert "from friday_core.observability.sink import install as install_sink" in source


def test_the_api_reads_the_shared_store_not_its_own_collector():
    """The bug this whole module exists for: the viewer reading a collector
    that never sees a voice turn."""
    main = (ROOT / "apps" / "api" / "main.py").read_text()
    section = main[main.index('@app.get("/api/traces")'):
                   main.index('@app.get("/api/dashboard/status")')]

    assert "shared_spans" in section
    assert "collector().spans()" not in section


# ── ordering across the boundary ────────────────────────────────────────────

def test_remote_spans_are_ordered_by_wall_clock_not_monotonic_time():
    """start_ns is MONOTONIC and meaningless outside its own process. Sorting
    remote traces by it put them all in the same position, so the newest turn
    was never first in the viewer."""
    import time as _t

    redis = _FakeRedis()
    writer = RedisSpanSink(client=redis)

    older = _span(trace="tr_old"); older.ended_at = _t.time() - 60
    newer = _span(trace="tr_new"); newer.ended_at = _t.time()
    writer.record_span(older)
    writer.record_span(newer)

    spans = RedisSpanSink(client=redis).spans()
    newest_first = sorted(spans, key=lambda s: s.ended_at, reverse=True)

    assert [s.trace_id for s in newest_first] == ["tr_new", "tr_old"]
    assert all(s.start_ns == 0 for s in spans), (
        "monotonic values must NOT be faked across the boundary")


def test_the_wall_clock_survives_serialisation():
    import time as _t

    redis = _FakeRedis()
    original = _span()
    original.ended_at = _t.time()
    RedisSpanSink(client=redis).record_span(original)

    restored = RedisSpanSink(client=redis).spans()[0]

    assert restored.ended_at == pytest.approx(original.ended_at, abs=0.01)


def test_the_api_orders_the_list_by_wall_clock():
    main = (ROOT / "apps" / "api" / "main.py").read_text()
    section = main[main.index('@app.get("/api/traces")'):
                   main.index('@app.get("/api/traces/{trace_id}")')]

    assert "s.ended_at" in section
    assert "key=lambda s: s.start_ns" not in section


# ── tests must never touch the production store ─────────────────────────────

def test_auto_connect_is_refused_under_pytest():
    """Test spans with fixture ids like "tr_1" were found sitting in the
    production span store. Earlier in this project's history, test strings
    from a mocked orchestrator reached the user's real chat window through a
    shared Redis. A test that wants a sink passes one explicitly."""
    from friday_core.observability.sink import _redis

    assert _redis() is None, "a test just opened a connection to production Redis"


def test_a_default_constructed_sink_is_inert_in_tests():
    assert RedisSpanSink().available is False
