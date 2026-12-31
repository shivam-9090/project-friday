"""P0.3.1 — span emitter.

Acceptance criterion from plan.exucation.md:

    nested spans produce a correct tree; an exception inside a span sets error
    status and records the exception without swallowing it.

Plus the properties that make spans usable for causal debugging: code
attribution (so a failure names its own file), handled-failure recording (so a
degraded turn is not silently "successful"), and thread safety (FRIDAY's voice
path is full of threads).
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT))

from friday_core.observability.context import adopt, current, start_trace  # noqa: E402
from friday_core.observability.errors import FridayError, FridayFailure  # noqa: E402
from friday_core.observability.spans import (  # noqa: E402
    SpanStatus,
    cancelled,
    collector,
    current_span,
    fail,
    span,
    trace_summary,
)


@pytest.fixture(autouse=True)
def _clean():
    collector().clear()
    yield
    collector().clear()


# ── the tree ────────────────────────────────────────────────────────────────

def test_nested_spans_form_a_correct_tree():
    with start_trace() as ctx:
        with span("turn") as parent:
            with span("stt.transcribe") as child:
                with span("stt.decode") as grandchild:
                    pass

    assert child.parent_span_id == parent.span_id
    assert grandchild.parent_span_id == child.span_id
    assert parent.parent_span_id is None
    assert {s.trace_id for s in (parent, child, grandchild)} == {ctx.trace_id}


def test_siblings_share_a_parent():
    with start_trace():
        with span("turn") as parent:
            with span("a") as a:
                pass
            with span("b") as b:
                pass

    assert a.parent_span_id == b.parent_span_id == parent.span_id


def test_all_spans_are_recorded():
    with start_trace() as ctx:
        with span("turn"):
            with span("stt"):
                pass

    assert {s.name for s in collector().spans(ctx.trace_id)} == {"turn", "stt"}


def test_a_span_outside_a_trace_still_works():
    """Instrumentation must never require the caller to have set up a trace."""
    with span("orphan") as s:
        pass

    assert s.trace_id.startswith("tr_")
    assert s.status == SpanStatus.OK


# ── status and errors ───────────────────────────────────────────────────────

def test_a_clean_span_is_ok():
    with span("x") as s:
        pass
    assert s.status == SpanStatus.OK
    assert s.error is None


def test_an_exception_sets_error_status_and_does_not_swallow_it():
    with pytest.raises(ValueError, match="boom"):
        with span("x") as s:
            raise ValueError("boom")

    assert s.status == SpanStatus.ERROR
    assert "boom" in s.error_detail
    assert s.error is FridayError.GEN_001


def test_a_classified_failure_keeps_its_code():
    with pytest.raises(FridayFailure):
        with span("tts.synthesize") as s:
            raise FridayFailure(FridayError.TTS_001, "no buffer", engine="kokoro")

    assert s.error is FridayError.TTS_001
    assert s.error_detail == "no buffer"
    assert s.attributes["engine"] == "kokoro"


def test_an_unclassified_error_is_itself_a_signal():
    """GEN-001 appearing means a code is missing from the taxonomy."""
    with pytest.raises(RuntimeError):
        with span("x") as s:
            raise RuntimeError("something")

    assert s.error is FridayError.GEN_001


def test_a_handled_failure_can_be_recorded_without_raising():
    """A degraded turn must not look successful. This is the Incident C shape:
    everything 'worked' and the user heard nothing."""
    with span("audio.playback") as s:
        fail(FridayError.OUT_004, "speech text existed, nothing played")

    assert s.status == SpanStatus.ERROR
    assert s.error is FridayError.OUT_004


def test_cancellation_is_a_distinct_terminal_state():
    """Barge-in is not a failure. L1 lists cancellation as legitimate."""
    with span("tts.synthesize") as s:
        cancelled("user barged in")

    assert s.status == SpanStatus.CANCELLED
    assert s.error is None


def test_a_failing_child_does_not_mark_the_parent_ok_by_accident():
    with span("turn") as parent:
        with span("child") as child:
            fail(FridayError.STT_001)

    assert child.failed
    assert parent.status == SpanStatus.OK, (
        "the parent's own status is its own; the analyser walks children"
    )


def test_fail_outside_a_span_is_a_no_op():
    fail(FridayError.STT_001)   # must not raise


# ── timing ──────────────────────────────────────────────────────────────────

def test_duration_is_measured():
    import time as _t
    with span("x") as s:
        _t.sleep(0.01)

    assert s.duration_ms is not None
    assert s.duration_ms >= 9

def test_duration_is_none_while_open():
    with span("x") as s:
        assert s.duration_ms is None


# ── code attribution (friday-black-boc.md §3) ───────────────────────────────

def _helper_that_opens_a_span():
    with span("deep.work") as s:
        return s


def test_a_span_names_the_function_that_created_it():
    """So a failure points at the right file instead of starting an
    archaeological expedition."""
    s = _helper_that_opens_a_span()

    assert s.function == "_helper_that_opens_a_span"
    assert "test_spans" in s.module


def test_build_identity_is_attached():
    with span("x") as s:
        pass
    payload = s.to_dict()

    assert payload["git_commit"]
    assert payload["host"]
    assert payload["build_id"]


def test_component_defaults_to_the_name_prefix():
    with span("tts.synthesize") as s:
        pass
    assert s.component == "tts"


def test_component_can_be_explicit():
    with span("synthesize", component="kokoro") as s:
        pass
    assert s.component == "kokoro"


# ── attributes and events ───────────────────────────────────────────────────

def test_attributes_and_events_are_captured():
    with span("stt", model="large-v3") as s:
        s.set(chars=42)
        s.event("partial", text="check the")

    assert s.attributes == {"model": "large-v3", "chars": 42}
    assert s.events[0][1] == "partial"


# ── threads ─────────────────────────────────────────────────────────────────

def test_a_thread_that_adopts_the_trace_produces_spans_on_it():
    """The voice path runs the barge monitor and both TTS workers on threads."""
    with start_trace() as ctx:
        def work(c):
            with adopt(c):
                with span("tts.play"):
                    pass

        t = threading.Thread(target=work, args=(current(),))
        t.start(); t.join()

    names = {s.name for s in collector().spans(ctx.trace_id)}
    assert "tts.play" in names


def test_concurrent_spans_do_not_corrupt_each_others_parents():
    done = threading.Barrier(4)

    def work():
        with span("outer") as o:
            with span("inner") as i:
                assert i.parent_span_id == o.span_id
        done.wait()

    threads = [threading.Thread(target=work) for _ in range(3)]
    for t in threads: t.start()
    done.wait()
    for t in threads: t.join()

    inners = [s for s in collector().spans() if s.name == "inner"]
    assert len(inners) == 3
    assert len({s.parent_span_id for s in inners}) == 3, "parents got crossed"


# ── the collector ───────────────────────────────────────────────────────────

def test_the_collector_is_bounded():
    """A long-running process must not leak spans forever."""
    from friday_core.observability.spans import SpanCollector, Span

    c = SpanCollector(capacity=10)
    for i in range(50):
        c.record(Span(name=f"s{i}", span_id=str(i), trace_id="t",
                      parent_span_id=None, start_ns=0, end_ns=1))

    assert len(c.spans()) == 10


def test_a_broken_subscriber_cannot_break_a_turn():
    from friday_core.observability.spans import SpanCollector, Span

    c = SpanCollector()
    c.subscribe(lambda s: (_ for _ in ()).throw(RuntimeError("bad subscriber")))
    c.record(Span(name="x", span_id="1", trace_id="t",
                  parent_span_id=None, start_ns=0, end_ns=1))   # must not raise

    assert len(c.spans()) == 1


# ── trace summary (feeds the analyser) ──────────────────────────────────────

def test_the_summary_picks_the_earliest_stage_as_root_cause():
    """The real cascade from Incident B/C, end to end through spans."""
    with start_trace() as ctx:
        with span("turn"):
            with span("llm.generate"):
                fail(FridayError.LLM_004, "budget exhausted in reasoning")
            with span("tts.synthesize"):
                fail(FridayError.TTS_003, "stream never fed")
            with span("audio.playback"):
                fail(FridayError.OUT_004, "nothing played")

    summary = trace_summary(ctx.trace_id)

    assert summary["failed"] is True
    assert summary["root_cause"] is FridayError.LLM_004, (
        "reading the log tail blames playback; the bug is in the model"
    )


def test_a_clean_trace_has_no_root_cause():
    with start_trace() as ctx:
        with span("turn"):
            pass

    summary = trace_summary(ctx.trace_id)
    assert summary["failed"] is False
    assert summary["root_cause"] is None


def test_the_summary_is_ordered_by_start_time():
    with start_trace() as ctx:
        with span("first"): pass
        with span("second"): pass
        with span("third"): pass

    names = [s["name"] for s in trace_summary(ctx.trace_id)["spans"]]
    assert names == ["first", "second", "third"]
