"""P1.2.3 — semantic turn detection.

Acceptance criterion from plan.exucation.md:

    the canonical case — "I think first we should change the..." [2s pause]
    "...mobile architecture." — does not trigger a response at the pause.
    Measured over a recorded set of >=30 such utterances, false-endpoint rate
    <5%.

A false endpoint is committing while the speaker is still going — cutting
someone off. That is the failure being measured, and it is not symmetric with
its opposite: being interrupted derails a conversation and is remembered,
whereas answering 200ms later is not noticed.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT))

from friday_core.realtime.turn_detector import (  # noqa: E402
    TurnDetector,
    TurnSignals,
    acoustic_completeness,
    from_config,
    linguistic_completeness,
)
from realtime._turn_corpus import corpus  # noqa: E402


def _detector(**kwargs) -> TurnDetector:
    return TurnDetector(**kwargs)


def _decide(transcript, silence, detector=None, vad_active=False):
    detector = detector or _detector()
    return detector.decide(TurnSignals(transcript=transcript,
                                       silence_seconds=silence,
                                       vad_active=vad_active))


# ── THE canonical case ──────────────────────────────────────────────────────

def test_the_canonical_pause_does_not_end_the_turn():
    """"I think first we should change the..." [2 second pause]

    A stopwatch says finished. The words say the speaker stopped on a
    determiner, which English does not permit as an ending."""
    decision = _decide("i think first we should change the", 2.0)

    assert decision.commit is False
    assert "cannot end a sentence" in decision.reason


def test_the_completed_sentence_does_end_the_turn():
    decision = _decide("i think first we should change the mobile architecture.", 0.7)

    assert decision.commit is True


def test_the_pause_alone_would_have_committed():
    """Proof the linguistic signal is doing the work: with the words removed,
    the same 2s pause commits."""
    with_words = _decide("i think first we should change the", 2.0)
    without = _decide("", 2.0)

    assert with_words.commit is False
    assert without.commit is True


# ── THE accuracy criterion ──────────────────────────────────────────────────

def test_false_endpoint_rate_is_under_five_percent():
    cases = corpus()
    assert len(cases) >= 30, f"corpus too small: {len(cases)}"

    unfinished = [c for c in cases if not c.finished]
    false_endpoints = [
        c for c in unfinished
        if _decide(c.transcript, c.silence).commit
    ]

    rate = len(false_endpoints) / len(unfinished)
    assert rate < 0.05, (
        f"false endpoint rate {rate:.0%} over {len(unfinished)} unfinished "
        f"utterances:\n  " + "\n  ".join(c.name for c in false_endpoints))


def test_finished_utterances_are_still_committed():
    """The detector must not achieve its false-endpoint rate by never
    committing — that would be a different, worse failure."""
    cases = [c for c in corpus() if c.finished]

    missed = [c for c in cases if not _decide(c.transcript, c.silence).commit]

    rate = len(missed) / len(cases)
    assert rate <= 0.10, (
        f"missed {rate:.0%} of finished utterances:\n  " +
        "\n  ".join(c.name for c in missed))


@pytest.mark.parametrize("case", corpus(), ids=lambda c: c.name)
def test_every_corpus_case_produces_a_reasoned_decision(case):
    decision = _decide(case.transcript, case.silence)

    assert 0.0 <= decision.probability <= 1.0
    assert decision.reason


# ── linguistic completeness ─────────────────────────────────────────────────

@pytest.mark.parametrize("text", [
    "we should change the", "check the backend and", "it failed because",
    "i need you to", "the problem is", "so the thing is um", "can you check uh",
])
def test_dangling_text_scores_as_incomplete(text):
    probability, _ = linguistic_completeness(text)
    assert probability < 0.2


@pytest.mark.parametrize("text", [
    "check whether docker is running.", "what is using the most gpu memory?",
    "stop!", "restart the backend container", "open youtube",
])
def test_finished_text_scores_as_complete(text):
    probability, _ = linguistic_completeness(text)
    assert probability >= 0.7


def test_a_hesitation_is_the_strongest_incompleteness_signal():
    filler, _ = linguistic_completeness("so the thing is um")
    dangling, _ = linguistic_completeness("so the thing is")

    assert filler < dangling


def test_an_empty_transcript_commits_nothing_either_way():
    """Nothing transcribed says nothing about completeness; the pause decides."""
    probability, reason = linguistic_completeness("")

    assert probability == 0.5
    assert "no transcript" in reason


def test_a_single_word_reads_as_a_complete_short_answer():
    """"yes" and "louder" are finished; treating short as unfinished would
    make every quick answer wait."""
    assert linguistic_completeness("yes")[0] >= 0.7


def test_a_dangling_word_beats_a_full_stop():
    """The opposite of what this test used to assert, and the measurement is
    why.

    It read: "If STT emitted a full stop, believe it." Thirty synthesised
    utterances through faster-whisper showed that whisper punctuates a
    trailing-off sentence as though it were finished — "...is that it.",
    "...because.", "...is probably." With punctuation checked first, every one
    of those read as complete: a 73% false-endpoint rate against a 5% bar,
    each one a turn where she would have interrupted mid-thought.

    A transcriber's full stop is a guess about prosody. "Ends on 'because'" is
    a fact about English. When they disagree, the fact wins.
    """
    assert linguistic_completeness("we should change the.")[0] < 0.5
    assert linguistic_completeness("let me think about this because.")[0] < 0.5
    assert linguistic_completeness("the reason it fails is probably.")[0] < 0.5


def test_a_question_mark_does_beat_a_dangling_word():
    """Nobody trails off INTO a question mark. Interrogative intonation is the
    one thing a transcriber hears reliably, and it marks a speech act rather
    than guessing at a pause.

    Measured: without this, "what time is it?" — which ends on the pronoun
    "it" — was held back as unfinished, turning a fixed false-endpoint rate
    into a missed one."""
    assert linguistic_completeness("what time is it?")[0] > 0.9
    assert linguistic_completeness("are you there?")[0] > 0.9


def test_punctuation_still_counts_when_the_words_do_not_object():
    assert linguistic_completeness("check the docker containers.")[0] > 0.9


def test_no_pause_is_no_evidence_of_an_ending():
    assert acoustic_completeness(0.0, soft=0.45, hard=1.2)[0] == 0.0


def test_a_long_pause_is_maximal_evidence():
    assert acoustic_completeness(2.0, soft=0.45, hard=1.2)[0] == 1.0


def test_the_pause_score_rises_monotonically():
    scores = [acoustic_completeness(s, soft=0.45, hard=1.2)[0]
              for s in (0.1, 0.3, 0.5, 0.8, 1.1, 1.5)]

    assert scores == sorted(scores)


# ── still speaking ──────────────────────────────────────────────────────────

def test_an_active_voice_is_never_an_endpoint():
    decision = _decide("check the backend", 0.0, vad_active=True)

    assert decision.commit is False
    assert decision.reason == "still speaking"


def test_a_breath_is_not_an_ending():
    assert _decide("check the backend", 0.15).commit is False


# ── the ceiling ─────────────────────────────────────────────────────────────

def test_trailing_off_forever_still_gets_an_answer():
    """Waiting indefinitely for grammar that is never coming is a worse
    failure than answering an unfinished thought."""
    decision = _decide("i was going to ask about the", 3.5)

    assert decision.commit is True
    assert decision.forced is True
    assert "committing anyway" in decision.reason


def test_the_ceiling_is_visible_rather_than_hidden_in_the_probability():
    """A forced commit must be distinguishable from a confident one, or the
    traces will claim certainty the detector never had."""
    forced = _decide("i was going to ask about the", 3.5)
    genuine = _decide("check whether docker is running.", 0.8)

    assert forced.forced is True
    assert genuine.forced is False


def test_the_ceiling_is_configurable():
    patient = _detector(max_wait_seconds=10.0)

    assert _decide("i was going to ask about the", 3.5, patient).commit is False


# ── the model slot ──────────────────────────────────────────────────────────

def test_a_model_is_blended_not_obeyed():
    """The model is evidence, not an oracle. A model insisting the canonical
    dangling case is finished must not by itself override the words."""
    model = MagicMock()
    model.completion_probability.return_value = 1.0

    decision = _decide("i think first we should change the", 0.6,
                       _detector(model=model))

    assert decision.model == 1.0
    assert decision.commit is False


def test_a_model_shifts_a_borderline_decision():
    borderline = "check the logs"
    without = _decide(borderline, 0.5)

    model = MagicMock()
    model.completion_probability.return_value = 1.0
    with_model = _decide(borderline, 0.5, _detector(model=model))

    assert with_model.probability > without.probability


def test_a_broken_model_never_breaks_a_turn():
    model = MagicMock()
    model.completion_probability.side_effect = RuntimeError("model died")

    decision = _decide("check whether docker is running.", 0.8,
                       _detector(model=model))

    assert decision.model is None
    assert decision.commit is True


def test_the_detector_works_with_no_model_at_all():
    """LiveKit's turn detector is not installed here; the heuristic must stand
    alone rather than the whole component being inert."""
    assert _detector().model is None
    assert _decide("check whether docker is running.", 0.8).commit is True


# ── configuration ───────────────────────────────────────────────────────────

def test_config_drives_the_thresholds():
    cfg = MagicMock()
    cfg.audio.turn_detection.soft_pause_seconds = 0.3
    cfg.audio.turn_detection.hard_pause_seconds = 1.0
    cfg.audio.turn_detection.commit_threshold = 0.7
    cfg.audio.turn_detection.max_wait_seconds = 5.0
    cfg.audio.turn_detection.linguistic_weight = 0.8

    detector = from_config(cfg)

    assert detector.soft_pause == 0.3
    assert detector.threshold == 0.7
    assert detector.max_wait_seconds == 5.0


def test_a_bad_config_value_falls_back_rather_than_crashing():
    cfg = MagicMock()
    cfg.audio.turn_detection.commit_threshold = "not a number"

    assert from_config(cfg).threshold == 0.6


def test_missing_config_yields_working_defaults():
    cfg = MagicMock()
    cfg.audio = None

    detector = from_config(cfg)

    assert detector.soft_pause > 0
    assert detector.max_wait_seconds > detector.hard_pause
