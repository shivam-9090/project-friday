"""The trace id is not advisory.

`analyze(trace_id, spans=everything)` ignored `trace_id` whenever the caller
supplied the spans, so it diagnosed the whole collection as one turn and
returned the earliest failure in it. Every question "why did THIS turn fail"
got the answer for the first failure ever recorded.

Latent rather than live: all four production callers filter first, which is
itself the tell — a function whose primary argument only works when every
caller compensates for it is a trap. Two things fell into it. Six tests in
`test_causal_analyzer.py` passed "tr_1" while their spans carried "tr_case",
and passed anyway: the tests written to validate the analyser were validating
it through the bug. And a measurement harness written the obvious way scored
the analyser at 20% when it was actually at 100%.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from friday_core.observability.analyzer import analyze  # noqa: E402
from friday_core.observability.errors import FridayError  # noqa: E402
from observability._trace_corpus import _span  # noqa: E402


def test_supplied_spans_are_still_filtered_by_trace_id():
    everything = [
        _span("voice.turn", outcome="silent_failure", trace_id="tr_first"),
        _span("stt.transcribe", error=FridayError.STT_001, trace_id="tr_first"),
        _span("voice.turn", outcome="silent_failure", trace_id="tr_second"),
        _span("tts.speak", error=FridayError.OUT_004, trace_id="tr_second"),
    ]

    second = analyze("tr_second", spans=everything, incidents=[])

    assert second.primary_failure is FridayError.OUT_004


def test_the_earliest_failure_does_not_win_across_traces():
    """The exact shape of the bug: the first failure recorded answered for
    every later turn."""
    everything = [
        _span("stt.transcribe", error=FridayError.STT_001, trace_id="tr_a"),
        _span("tool.run_shell", error=FridayError.TOOL_004, trace_id="tr_b"),
        _span("llm.generate", error=FridayError.LLM_004, trace_id="tr_c"),
    ]

    assert analyze("tr_b", spans=everything, incidents=[]).primary_failure is \
        FridayError.TOOL_004
    assert analyze("tr_c", spans=everything, incidents=[]).primary_failure is \
        FridayError.LLM_004


def test_filtering_is_harmless_when_the_caller_already_filtered():
    """The four production call sites pass a pre-filtered list. Filtering
    again must not change their answer."""
    spans = [_span("voice.turn", outcome="silent_failure"),
             _span("tts.speak", error=FridayError.OUT_004)]

    assert analyze("tr_case", spans=spans, incidents=[]).primary_failure is \
        FridayError.OUT_004


def test_a_span_with_no_trace_belongs_to_whoever_holds_it():
    """Several call sites and tests build spans without a trace id. Dropping
    those would turn a filter into silent data loss."""
    orphan = _span("tts.speak", error=FridayError.OUT_004, trace_id="")

    assert analyze("tr_anything", spans=[orphan], incidents=[]).failed is True


def test_a_trace_with_nothing_of_its_own_is_not_blamed_for_another():
    other = _span("stt.transcribe", error=FridayError.STT_001,
                  trace_id="tr_other")

    assert analyze("tr_mine", spans=[other], incidents=[]).failed is False
