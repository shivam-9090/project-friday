"""P0.5.1 — deterministic causal analysis.

Acceptance criterion from plan.exucation.md:

    for a corpus of >=20 recorded failing traces, the analyser's root cause
    matches hand-labelled truth in >=90% of cases.

The corpus lives in `_trace_corpus.py`, which is explicit about which cases
are real incidents and which are constructed.

Law L2 is the other subject here: no model appears anywhere in the analyser.
`test_the_analyser_uses_no_model` asserts that structurally, because the
moment an LLM is allowed to decide the cause, the output stops being evidence
and becomes plausible narration.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT))

from friday_core.observability.analyzer import (  # noqa: E402
    CONSEQUENCES,
    USER_IMPACT,
    Diagnosis,
    analyze,
)
from friday_core.observability.errors import FridayError, Stage  # noqa: E402
from observability._trace_corpus import corpus  # noqa: E402


# ── THE accuracy criterion ──────────────────────────────────────────────────

def test_the_analyser_matches_hand_labelled_truth_on_the_corpus():
    cases = corpus()
    assert len(cases) >= 20, f"corpus too small: {len(cases)}"

    wrong = []
    for case in cases:
        got = analyze("tr_case", spans=case.spans, incidents=case.incidents)
        if got.primary_failure is not case.expected:
            wrong.append(
                f"{case.name}: expected {case.expected.code}, "
                f"got {got.primary_failure.code if got.primary_failure else None}")

    accuracy = 1 - len(wrong) / len(cases)
    assert accuracy >= 0.90, (
        f"accuracy {accuracy:.0%} over {len(cases)} cases\n  " + "\n  ".join(wrong))


def test_it_is_right_on_every_incident_that_actually_happened():
    """The constructed cases can be argued with. These four are not
    hypothetical — being wrong on any of them means the analyser would have
    misled a real debugging session."""
    for case in [c for c in corpus() if c.real]:
        got = analyze("tr_case", spans=case.spans, incidents=case.incidents)
        assert got.primary_failure is case.expected, (
            f"{case.name}: expected {case.expected.code}, got "
            f"{got.primary_failure.code if got.primary_failure else None}")


# ── the rule that makes it work ─────────────────────────────────────────────

def test_the_earliest_stage_wins_over_the_loudest_symptom():
    """Reading a log tail surfaces the LAST failure. The bug is upstream."""
    case = next(c for c in corpus() if c.name.startswith("reasoning preamble"))

    got = analyze("tr_case", spans=case.spans)

    assert got.primary_failure is FridayError.LLM_004
    assert FridayError.TTS_003 in got.cascade
    assert got.cascade[0] is FridayError.LLM_004, "cascade must be causally ordered"


def test_a_failure_only_an_invariant_noticed_is_still_diagnosed():
    """The silent-turn regression produced no span error at all — every
    component believed it had succeeded."""
    case = next(c for c in corpus() if c.name.startswith("silent turn"))

    got = analyze("tr_case", spans=case.spans, incidents=case.incidents)

    assert got.primary_failure is FridayError.OUT_004
    assert got.failed is True


def test_a_healthy_trace_is_not_diagnosed_as_broken():
    from observability._trace_corpus import _span

    got = analyze("tr_ok", spans=[_span("voice.turn", outcome="spoken")])

    assert got.failed is False
    assert got.primary_failure is None
    assert "completed normally" in got.summary()


def test_an_empty_trace_is_not_a_failure():
    got = analyze("tr_none", spans=[], incidents=[])
    assert got.failed is False


# ── confidence means something ──────────────────────────────────────────────

def test_a_lone_classified_failure_is_near_certain():
    from observability._trace_corpus import _span

    got = analyze("tr_case", spans=[
        _span("voice.turn", outcome="silent_failure"),
        _span("audio.playback", error=FridayError.OUT_003),
    ])

    assert got.confidence >= 0.95
    assert got.ambiguous is False


def test_a_clean_cascade_stays_confident():
    """One bug with several symptoms, all accounted for."""
    case = next(c for c in corpus() if c.name.startswith("reasoning preamble"))

    got = analyze("tr_case", spans=case.spans)

    assert got.confidence >= 0.9


def test_two_unrelated_failures_at_one_stage_lower_confidence():
    """Being honestly uncertain beats being confidently wrong — that was the
    lesson of diagnosing 'no tool was called' from an incomplete log."""
    case = next(c for c in corpus() if c.name.startswith("two unrelated"))

    got = analyze("tr_case", spans=case.spans)

    assert got.confidence < 0.7
    assert got.ambiguous is True


def test_an_unclassified_failure_admits_it_knows_only_where():
    from observability._trace_corpus import _span

    got = analyze("tr_case", spans=[
        _span("voice.turn", outcome="unknown"),
        _span("mystery.step", error=FridayError.GEN_001, detail="RuntimeError: ?"),
    ])

    assert got.primary_failure is FridayError.GEN_001
    assert got.confidence <= 0.5


def test_a_classified_failure_outranks_an_unclassified_one_at_the_same_stage():
    from observability._trace_corpus import _span

    got = analyze("tr_case", spans=[
        _span("voice.turn", outcome="unknown"),
        _span("a", error=FridayError.GEN_001),
        _span("b", error=FridayError.RUN_001),
    ])

    assert got.primary_failure is FridayError.RUN_001


# ── evidence, not narration (L2) ────────────────────────────────────────────

def test_the_diagnosis_carries_the_evidence_it_used():
    case = next(c for c in corpus() if c.name.startswith("bluetooth"))

    got = analyze("tr_case", spans=case.spans)

    assert any("span=audio.playback" in e for e in got.evidence)
    assert any("detail=" in e for e in got.evidence)


def test_downstream_failures_are_listed_as_evidence():
    case = next(c for c in corpus() if c.name.startswith("reasoning preamble"))

    got = analyze("tr_case", spans=case.spans)

    assert any("downstream=TTS-003" in e for e in got.evidence)


def test_the_diagnosis_names_a_responsible_component():
    """"Where do I look first" is most of the value."""
    for case in corpus():
        got = analyze("tr_case", spans=case.spans, incidents=case.incidents)
        assert got.responsible_component, f"{case.name} named no component"


def test_the_component_includes_the_function_when_known():
    from observability._trace_corpus import _span

    sp = _span("tts.synthesize", error=FridayError.TTS_001)
    sp.module, sp.function = "friday.tts", "say_stream"

    got = analyze("tr_case", spans=[_span("voice.turn", outcome="x"), sp])

    assert "say_stream" in got.responsible_component


def test_the_analyser_uses_no_model():
    """L2, asserted structurally. The moment a model decides the cause, the
    output stops being evidence and becomes plausible narration."""
    source = (ROOT / "friday_core" / "observability" / "analyzer.py").read_text()

    for forbidden in ("requests", "ollama", "gpt", "openai", "llm_call", "_chat"):
        assert forbidden not in source.lower(), (
            f"the analyser references {forbidden!r} — it must stay deterministic")


# ── user-facing translation ─────────────────────────────────────────────────

def test_the_diagnosis_says_what_the_user_experienced():
    case = next(c for c in corpus() if c.name.startswith("silent turn"))

    got = analyze("tr_case", spans=case.spans, incidents=case.incidents)

    assert "heard nothing" in got.user_impact


def test_every_user_visible_failure_has_plain_language_impact():
    """A code the user can experience but that cannot be explained in plain
    words is a code that will be explained badly."""
    missing = [e.code for e in FridayError
               if e.user_visible and e not in USER_IMPACT
               and e is not FridayError.GEN_001]

    assert missing == [], f"no plain-language impact for: {missing}"


# ── the consequence map ─────────────────────────────────────────────────────

def test_consequences_always_point_downstream():
    """A cause cannot occur after its effect. A backwards entry would make the
    analyser confidently blame a symptom."""
    for cause, effects in CONSEQUENCES.items():
        for effect in effects:
            assert effect.stage.value >= cause.stage.value, (
                f"{cause.code} (stage {cause.stage.name}) lists {effect.code} "
                f"(stage {effect.stage.name}) as a consequence")


def test_nothing_is_its_own_consequence():
    for cause, effects in CONSEQUENCES.items():
        assert cause not in effects, f"{cause.code} lists itself"


# ── shape ───────────────────────────────────────────────────────────────────

def test_the_diagnosis_serialises_for_the_dashboard():
    case = next(c for c in corpus() if c.real)

    payload = analyze("tr_case", spans=case.spans, incidents=case.incidents).to_dict()

    assert payload["code"]
    assert payload["evidence"]
    assert 0.0 <= payload["confidence"] <= 1.0
    assert isinstance(payload["cascade"], list)


def test_the_summary_is_one_readable_line():
    case = next(c for c in corpus() if c.real)

    line = analyze("tr_case", spans=case.spans, incidents=case.incidents).summary()

    assert "\n" not in line
    assert case.expected.code in line


@pytest.mark.parametrize("case", corpus(), ids=lambda c: c.name)
def test_every_case_produces_a_complete_diagnosis(case):
    """Whatever the verdict, the shape must always be usable."""
    got = analyze("tr_case", spans=case.spans, incidents=case.incidents)

    assert isinstance(got, Diagnosis)
    assert got.failed is True
    assert got.primary_failure is not None
    assert got.evidence
    assert got.user_impact
    assert isinstance(got.stage, Stage)
