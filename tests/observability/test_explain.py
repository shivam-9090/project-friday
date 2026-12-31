"""P0.5.2 — "Friday, why didn't that work?"

Acceptance criteria from plan.exucation.md:

    asking "why didn't you answer me?" after an induced TTS failure produces
    an explanation naming the real stage. A test asserts the model's output
    introduces no component name absent from the evidence.

The second half is the one that matters. An explanation that sounds fluent
and blames the wrong component is worse than a blunt one that is right — a
confident wrong diagnosis is precisely what cost hours on 2026-08-09. So the
model's wording is checked against the evidence and discarded if it wanders.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT))

from friday_core.observability.analyzer import analyze  # noqa: E402
from friday_core.observability.errors import FridayError  # noqa: E402
from friday_core.observability.explain import (  # noqa: E402
    deterministic_text,
    explain,
    explain_last_failure,
    explain_turn,
    verify,
)
from friday_core.observability.spans import collector, span  # noqa: E402
from friday_core.observability import start_trace  # noqa: E402
from friday_core.observability.incidents import store as incident_store  # noqa: E402
from observability._trace_corpus import corpus  # noqa: E402


@pytest.fixture(autouse=True)
def _clean():
    collector().clear()
    incident_store().clear()
    yield
    collector().clear()
    incident_store().clear()


def _diagnosis(case_name):
    case = next(c for c in corpus() if c.name.startswith(case_name))
    return analyze("tr_case", spans=case.spans, incidents=case.incidents)


# ── the acceptance test ─────────────────────────────────────────────────────

def test_an_induced_tts_failure_is_explained_by_naming_the_real_stage():
    d = _diagnosis("synthesis failed outright")

    text = explain(d).text

    assert "TTS-001" in text
    assert "synthes" in text.lower()
    assert "tts.py" in text


def test_the_explanation_names_the_upstream_cause_not_the_symptom():
    """The cascade that blamed Kokoro for a model bug three stages up."""
    d = _diagnosis("reasoning preamble")

    text = explain(d).text

    assert "LLM-004" in text
    assert "brain.py" in text
    # the symptoms are mentioned as consequences, never as the cause
    assert "followed from it" in text


def test_a_healthy_turn_says_so():
    from observability._trace_corpus import _span

    d = analyze("tr_ok", spans=[_span("voice.turn", outcome="spoken")])

    assert "normally" in explain(d).text


# ── L2: the model may phrase, never invent ──────────────────────────────────

def test_a_model_that_invents_a_component_is_rejected():
    """THE guard. The analysis blamed synthesis; the model blames Bluetooth."""
    d = _diagnosis("synthesis failed outright")

    result = explain(d, phrase=lambda p: "Your Bluetooth earbuds dropped out.")

    assert result.verified is False
    assert result.phrased_by_model is False
    assert "bluetooth" in result.rejection_reason.lower()
    assert result.text == deterministic_text(d), "must fall back to the truth"


def test_a_model_that_invents_an_error_code_is_rejected():
    d = _diagnosis("synthesis failed outright")

    result = explain(d, phrase=lambda p: "It failed with OUT-003 on the way out.")

    assert result.verified is False
    assert "OUT-003" in result.rejection_reason


def test_a_faithful_phrasing_is_accepted():
    d = _diagnosis("synthesis failed outright")

    result = explain(
        d, phrase=lambda p: "I had the answer ready, but my voice failed to "
                            "synthesise, so nothing came out.")

    assert result.phrased_by_model is True
    assert result.verified is True
    assert "synthesise" in result.text


def test_a_model_may_mention_components_that_ARE_in_the_evidence():
    """The guard must not be so strict that honest phrasing is impossible."""
    d = _diagnosis("bluetooth route disappeared")

    result = explain(d, phrase=lambda p: "The Bluetooth output disappeared "
                                         "just before playback started.")

    assert result.phrased_by_model is True


def test_an_unavailable_model_still_produces_an_explanation():
    """An explanation must always exist — that is the entire point."""
    def broken(prompt):
        raise RuntimeError("ollama is down")

    d = _diagnosis("synthesis failed outright")
    result = explain(d, phrase=broken)

    assert result.text == deterministic_text(d)
    assert "model unavailable" in result.rejection_reason


def test_an_empty_model_reply_falls_back():
    d = _diagnosis("synthesis failed outright")

    result = explain(d, phrase=lambda p: "   ")

    assert result.text == deterministic_text(d)
    assert result.phrased_by_model is False


def test_the_model_only_ever_sees_the_structured_analysis():
    """It cannot reach raw logs or spans, so it has nothing to speculate from."""
    seen = {}
    d = _diagnosis("synthesis failed outright")

    explain(d, phrase=lambda p: seen.setdefault("prompt", p) or "my voice failed")

    prompt = seen["prompt"]
    assert "TTS-001" in prompt
    assert "may not" not in prompt.lower() or "Do NOT" in prompt
    assert "Do NOT propose any cause that is not in the analysis." in prompt


@pytest.mark.parametrize("invented", [
    "The GPU ran out of memory.",
    "Redis was unreachable.",
    "Your wifi dropped.",
    "The microphone stopped working.",
    "Docker had restarted.",
])
def test_common_fabrications_are_all_caught(invented):
    d = _diagnosis("synthesis failed outright")

    assert explain(d, phrase=lambda p: invented).verified is False


def test_verify_accepts_wording_that_stays_inside_the_evidence():
    d = _diagnosis("synthesis failed outright")

    ok, reason = verify("I couldn't turn the answer into speech.", d)

    assert ok is True
    assert reason == ""


# ── uncertainty is stated, not hidden ───────────────────────────────────────

def test_an_ambiguous_diagnosis_admits_it():
    d = _diagnosis("two unrelated failures")

    text = explain(d).text

    assert "not certain" in text.lower()


def test_the_prompt_tells_the_model_when_it_is_uncertain():
    seen = {}
    d = _diagnosis("two unrelated failures")

    explain(d, phrase=lambda p: seen.setdefault("p", p) or "several things broke")

    assert "uncertain" in seen["p"].lower()


# ── the live entry points ───────────────────────────────────────────────────

def test_explain_turn_reads_the_real_collector():
    with start_trace() as ctx:
        with span("voice.turn", component="assistant") as t:
            t.set(outcome="silent_failure", had_speech_text=True,
                  audio_delivered=False)
            with span("tts.synthesize", component="tts"):
                from friday_core.observability.spans import fail
                fail(FridayError.TTS_001, "kokoro returned an empty buffer")

    result = explain_turn(ctx.trace_id)

    assert result.diagnosis.primary_failure is FridayError.TTS_001
    assert "TTS-001" in result.text


def test_why_didnt_you_answer_me_resolves_to_the_last_turn():
    with start_trace():
        with span("voice.turn", component="assistant") as t:
            t.set(outcome="spoken", had_speech_text=True, audio_delivered=True)
    with start_trace():
        with span("voice.turn", component="assistant") as t:
            t.set(outcome="silent_failure", had_speech_text=True,
                  audio_delivered=False)
            with span("audio.playback", component="audio"):
                from friday_core.observability.spans import fail
                fail(FridayError.OUT_003, "device vanished")

    result = explain_last_failure()

    assert result is not None
    assert result.diagnosis.primary_failure is FridayError.OUT_003


def test_with_no_turns_at_all_there_is_nothing_to_explain():
    assert explain_last_failure() is None


# ── every case is explicable ────────────────────────────────────────────────

@pytest.mark.parametrize("case", corpus(), ids=lambda c: c.name)
def test_every_failure_in_the_corpus_produces_a_usable_explanation(case):
    d = analyze("tr_case", spans=case.spans, incidents=case.incidents)

    text = explain(d).text

    assert text and not text.endswith(" ")
    assert d.primary_failure.code in text
    assert len(text) < 400, "an explanation should be speakable, not a report"
