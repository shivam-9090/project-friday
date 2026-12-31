"""P0.2.1 — error taxonomy.

Acceptance criterion from plan.exucation.md:

    enum is complete against the source doc; a test asserts every code has a
    non-empty description and component.

Plus the property that makes the taxonomy worth having: root-cause selection
by pipeline stage. Reading a log tail naturally surfaces the LAST failure,
which in a cascade is the one furthest from the bug. That is not a
hypothetical — it is exactly how an empty-reply bug in the model got
attributed to the TTS engine for hours.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT))

from friday_core.observability.errors import (  # noqa: E402
    FridayError,
    FridayFailure,
    Stage,
    root_cause,
)


# ── completeness against friday-black-boc.md §4 ─────────────────────────────

@pytest.mark.parametrize("code", [
    "AUD-001", "AUD-002",
    "VAD-001",
    "TURN-001", "TURN-002",
    "STT-001", "STT-002", "STT-003",
    "LLM-001", "LLM-002", "LLM-003",
    "TOOL-001", "TOOL-002", "TOOL-003",
    "SPK-001",
    "TTS-001", "TTS-002",
    "OUT-001", "OUT-002", "OUT-003",
])
def test_every_code_from_the_source_document_exists(code):
    assert FridayError.by_code(code).code == code


def test_every_code_has_a_description_and_a_component():
    for member in FridayError:
        assert member.description.strip(), f"{member.code} has no description"
        assert member.component.strip(), f"{member.code} has no component"
        assert isinstance(member.stage, Stage)


def test_codes_are_unique():
    codes = [m.code for m in FridayError]
    assert len(codes) == len(set(codes))


def test_an_unknown_code_degrades_instead_of_raising():
    """A newer process must be able to report an incident to an older one
    without taking it down."""
    assert FridayError.by_code("ZZZ-999") is FridayError.GEN_001


# ── the codes added for incidents that had no name ──────────────────────────

def test_budget_exhaustion_is_distinct_from_an_empty_reply():
    """LLM-003 (the model said nothing) and LLM-004 (the model was cut off
    before it could say anything) have different fixes. Conflating them is
    what sent debugging at the TTS engine."""
    assert FridayError.LLM_004 is not FridayError.LLM_003
    assert "budget" in FridayError.LLM_004.description.lower()


def test_there_is_a_code_for_speech_generated_but_never_heard():
    """The regression that shipped silently: everything upstream succeeded and
    the user still heard nothing. A failure with no name cannot be alerted on."""
    assert FridayError.OUT_004.user_visible is True
    assert FridayError.OUT_004.stage is Stage.AUDIO_OUT


def test_there_is_a_code_for_claiming_success_without_evidence():
    assert FridayError.TOOL_004.user_visible is True


def test_partial_vram_residency_is_classified():
    """It degraded replies from ~9s to 50s+ while startup claimed the model was
    resident."""
    assert "vram" in FridayError.LLM_005.description.lower()


# ── root cause selection ────────────────────────────────────────────────────

def test_the_earliest_stage_wins():
    """The real cascade: an empty reply from the model leaves the TTS stream
    unfed, which delivers no audio. Three failures, one bug — in the model."""
    cause = root_cause([
        FridayError.OUT_004,   # no audio delivered      (stage 100)
        FridayError.TTS_003,   # stream produced nothing (stage 90)
        FridayError.LLM_004,   # budget exhausted        (stage 60)  <- the bug
    ])

    assert cause is FridayError.LLM_004


def test_root_cause_is_order_independent():
    errors = [FridayError.LLM_004, FridayError.TTS_003, FridayError.OUT_004]
    assert root_cause(errors) is root_cause(list(reversed(errors)))


def test_a_single_failure_is_its_own_root_cause():
    assert root_cause([FridayError.OUT_003]) is FridayError.OUT_003


def test_no_failures_means_no_root_cause():
    assert root_cause([]) is None


def test_non_error_values_are_ignored():
    assert root_cause(["nonsense", None, FridayError.STT_001]) is FridayError.STT_001


def test_ties_within_a_stage_are_deterministic():
    """Two failures at the same stage must not pick a different winner run to
    run, or the same incident reports different causes each time."""
    pair = [FridayError.OUT_002, FridayError.OUT_001]
    assert root_cause(pair) is root_cause(list(reversed(pair)))


def test_stage_order_matches_the_pipeline():
    assert (Stage.AUDIO_IN < Stage.VAD < Stage.TURN < Stage.STT
            < Stage.LLM < Stage.TOOL < Stage.RESPONSE < Stage.TTS
            < Stage.AUDIO_OUT)


# ── the exception wrapper ───────────────────────────────────────────────────

def test_a_classified_failure_survives_being_caught_and_re_raised():
    """The point: the code does not decay into a bare string somewhere in the
    middle of the call stack."""
    try:
        try:
            raise FridayFailure(FridayError.TTS_001, "kokoro returned no buffer")
        except FridayFailure as exc:
            raise exc
    except FridayFailure as exc:
        assert exc.error is FridayError.TTS_001
        assert "kokoro" in exc.detail


def test_the_message_names_the_code_and_the_problem():
    exc = FridayFailure(FridayError.OUT_003, "device vanished")
    text = str(exc)

    assert "OUT-003" in text
    assert "Bluetooth" in text
    assert "device vanished" in text


def test_context_is_carried_for_the_analyser():
    exc = FridayFailure(FridayError.TOOL_001, "boom", tool="open_app", exit_code=4)

    assert exc.context == {"tool": "open_app", "exit_code": 4}


def test_str_of_an_error_is_its_code():
    """So codes interpolate cleanly into log lines and incident records."""
    assert f"{FridayError.OUT_003}" == "OUT-003"
