"""P3.2.3 — what FRIDAY is measurably good at.

Acceptance criterion from plan.exucation.md:

    reliability numbers derive from Phase 0 span history, not from
    hand-written constants.

The criterion is the design. Every reliability number in this system so far
has been asserted by a person: the source reliabilities in the belief bridge,
the defaults scattered through the epistemic layer. Asserted numbers are fine
as a starting point and dangerous as a permanent state, because nothing ever
contradicts them — a tool that fails half the time keeps its hand-written 0.95
forever, and every belief drawn from it inherits a confidence it never earned.

The spans have been recording every tool call and every stage since Phase 0.
That history IS the measurement, and it was already there.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from friday_core.life.capabilities import (  # noqa: E402
    MIN_SAMPLES, CapabilityProfile, SelfModel)

NOW = time.time()


def _spans(name, count, *, failed=0, ms=100.0, at=None):
    at = NOW if at is None else at
    return ([SimpleNamespace(name=name, duration_ms=ms, failed=True, ended_at=at)]
            * failed
            + [SimpleNamespace(name=name, duration_ms=ms, failed=False, ended_at=at)]
            * (count - failed))


# ── measured, not asserted ──────────────────────────────────────────────────

def test_reliability_comes_from_the_span_history():
    spans = _spans("tool.run_shell", 20, failed=2)

    profile = SelfModel().profile("tool.run_shell", spans)

    assert profile.attempts == 20
    assert profile.failures == 2
    assert profile.reliability == 0.9


def test_latency_comes_from_the_same_history():
    spans = _spans("tool.web_search", 20, ms=4000.0)

    profile = SelfModel().profile("tool.web_search", spans)

    assert profile.median_ms == 4000.0
    assert profile.p95_ms == 4000.0


def test_stages_are_profiled_as_well_as_tools():
    """§4 lists LLM, STT and TTS among the things she should know about
    herself, and the spans have them."""
    profiles = SelfModel().profiles(_spans("llm.generate", 30, ms=9000.0))

    assert profiles["llm.generate"].reliability == 1.0


def test_unrelated_spans_are_ignored():
    spans = _spans("voice.turn", 30) + _spans("tool.run_shell", 15)

    profiles = SelfModel().profiles(spans)

    assert set(profiles) == {"tool.run_shell"}


# ── not enough evidence is not a low score ──────────────────────────────────

def test_a_reliability_from_two_samples_is_not_a_reliability():
    """A confident 100% from two successes is worse than no number at all,
    because something downstream will weigh it."""
    profile = SelfModel().profile("tool.new_thing", _spans("tool.new_thing", 2))

    assert profile.reliability is None
    assert profile.known is False
    assert "not enough evidence" in profile.describe()


def test_the_threshold_is_reachable_in_a_day_of_real_use():
    assert MIN_SAMPLES == 10


def test_exactly_the_minimum_counts():
    profile = SelfModel().profile("tool.x", _spans("tool.x", MIN_SAMPLES))

    assert profile.known is True


def test_an_unmeasured_capability_reports_none_rather_than_zero():
    """Returning 0.0 for an unused tool would make everything new look
    broken."""
    assert SelfModel().reliability_of("tool.never_used", []) is None


def test_unmeasured_capabilities_are_not_listed_as_the_weakest():
    """"We do not know" is not evidence of being bad."""
    spans = _spans("tool.reliable", 30) + _spans("tool.new", 3, failed=3)

    weakest = SelfModel().weakest(spans)

    assert [p.name for p in weakest] == ["tool.reliable"]


def test_confidence_rises_with_evidence_and_saturates():
    """A rate from 200 observations is not twenty times better founded than
    one from ten, and pretending so would make old capabilities
    unchallengeable."""
    small = SelfModel().profile("tool.x", _spans("tool.x", 10))
    large = SelfModel().profile("tool.x", _spans("tool.x", 500))

    assert small.confidence < large.confidence
    assert large.confidence == 1.0


def test_nothing_observed_has_no_confidence():
    assert CapabilityProfile(name="x").confidence == 0.0


# ── recency ─────────────────────────────────────────────────────────────────

def test_old_history_falls_out_of_the_window():
    """A tool that failed constantly last month and has worked all week is
    working. An all-time average hides exactly that."""
    spans = (_spans("tool.x", 20, failed=20, at=NOW - 30 * 24 * 3600)
             + _spans("tool.x", 20, failed=0))

    profile = SelfModel().profile("tool.x", spans)

    assert profile.attempts == 20
    assert profile.reliability == 1.0


def test_the_window_can_be_narrowed():
    spans = (_spans("tool.x", 20, failed=20, at=NOW - 2 * 3600)
             + _spans("tool.x", 20, failed=0))

    recent = SelfModel(window=3600).profile("tool.x", spans)

    assert recent.attempts == 20
    assert recent.reliability == 1.0


def test_the_sample_count_travels_with_the_number():
    """A rate without its denominator cannot be judged."""
    profile = SelfModel().profile("tool.x", _spans("tool.x", 20, failed=2))

    assert "over 20 call(s)" in profile.describe()
    assert profile.as_dict()["attempts"] == 20


def test_when_it_was_last_used_is_recorded():
    profile = SelfModel().profile("tool.x", _spans("tool.x", 20))

    assert profile.last_used is not None


# ── the loop back into the epistemic layer ──────────────────────────────────

def test_a_measured_source_beats_the_asserted_table():
    """The reason this task exists. A tool called two hundred times has a
    record, and the record is better evidence about it than a number somebody
    typed."""
    from friday_core.cognition import bridge

    original = bridge.measured_reliability
    bridge.measured_reliability = lambda source: 0.42 if source == "tool.flaky" else None
    try:
        from friday_core.cognition import ir

        flaky = bridge.evidence_from(ir.observation("x", "y", "tool.flaky"))
        unknown = bridge.evidence_from(ir.observation("x", "y", "tool.docker"))

        assert flaky.source_reliability == 0.42
        assert unknown.source_reliability == 0.95     # the asserted fallback
    finally:
        bridge.measured_reliability = original


def test_an_unmeasured_source_falls_back_rather_than_scoring_zero():
    from friday_core.cognition import bridge, ir

    evidence = bridge.evidence_from(ir.observation("x", "y", "tool.brand_new"))

    assert evidence.source_reliability > 0.5


def test_a_broken_self_model_does_not_break_the_bridge():
    """This runs on every observation."""
    from friday_core.cognition import bridge

    import friday_core.life.capabilities as capabilities
    original = capabilities.self_model
    capabilities.self_model = lambda: (_ for _ in ()).throw(RuntimeError("x"))
    try:
        assert bridge.measured_reliability("tool.x") is None
    finally:
        capabilities.self_model = original


# ── reading it ──────────────────────────────────────────────────────────────

def test_the_slowest_capabilities_are_findable():
    spans = _spans("tool.fast", 20, ms=50.0) + _spans("tool.slow", 20, ms=9000.0)

    assert SelfModel().slowest(spans)[0].name == "tool.slow"


def test_the_profile_serialises():
    payload = SelfModel().profile("tool.x", _spans("tool.x", 20, failed=2)).as_dict()

    for key in ("name", "attempts", "failures", "reliability", "confidence",
                "median_ms", "known"):
        assert key in payload


def test_the_whole_model_serialises_with_its_gaps():
    spans = _spans("tool.known", 20) + _spans("tool.new", 3)

    payload = SelfModel().as_dict(spans)

    assert payload["measured"] == 1
    assert payload["unmeasured"] == 1


def test_no_history_produces_an_empty_model_rather_than_an_error():
    assert SelfModel().profiles([]) == {}
    assert SelfModel().as_dict([])["measured"] == 0
