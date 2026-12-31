"""P1.4.3 — telling "mhm" from "no, stop".

Acceptance criterion from plan.exucation.md:

    a corpus of >=40 labelled clips; backchannels interrupt <10% of the time,
    real interruptions succeed >95%.

Both numbers are measured against `tests/corpora/interruptions.py` below, as
rates rather than as a list of individual assertions — the criterion is
statistical and asserting it case by case would let a classifier that fails
the rate pass the suite by getting the easy ones right.

The barge monitor triggers on ENERGY and has no idea what was said, so today
"mhm" and "no, stop, check docker" both cut her off dead. Grunting agreement
at someone is how humans signal *keep going*; a system that stops every time
is one you learn to listen to in silence.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "backend"))

from corpora.interruptions import BACKCHANNEL, CORPUS, INTERRUPTION  # noqa: E402
from friday_core.realtime.backchannel import (  # noqa: E402
    Interruption, InterruptionClassifier, InterruptionVerdict, from_config,
    is_backchannel, normalise)


def _classify(entry, classifier=None):
    text, seconds, energy, _label = entry
    c = classifier or InterruptionClassifier()
    return c.classify(transcript=text, seconds=seconds, energy_ratio=energy)


# ── the acceptance numbers ──────────────────────────────────────────────────

def test_the_corpus_is_big_enough_to_measure():
    assert len(CORPUS) >= 40


def test_the_corpus_has_both_labels_in_useful_numbers():
    """A corpus of 39 interruptions and one backchannel would pass a rate test
    while measuring nothing."""
    for label in (BACKCHANNEL, INTERRUPTION):
        assert len([e for e in CORPUS if e[3] == label]) >= 15


def test_backchannels_interrupt_less_than_ten_percent_of_the_time():
    entries = [e for e in CORPUS if e[3] == BACKCHANNEL]
    wrong = [e for e in entries if _classify(e).interrupts]

    rate = len(wrong) / len(entries)

    assert rate < 0.10, f"{rate:.0%} of backchannels cut her off: {wrong}"


def test_real_interruptions_succeed_more_than_ninety_five_percent_of_the_time():
    entries = [e for e in CORPUS if e[3] == INTERRUPTION]
    missed = [e for e in entries if not _classify(e).interrupts]

    rate = 1 - len(missed) / len(entries)

    assert rate > 0.95, f"only {rate:.0%} of interruptions stopped her: {missed}"


def test_every_corpus_entry_gets_a_verdict():
    for entry in CORPUS:
        verdict = _classify(entry)
        assert isinstance(verdict, InterruptionVerdict)
        assert verdict.reason


# ── the words that matter most ──────────────────────────────────────────────

@pytest.mark.parametrize("word", ["no", "stop", "wait", "quiet", "cancel"])
def test_a_one_word_stop_always_stops_her(word):
    """One syllable, and the single most important thing to get right. A
    classifier that ignores "stop" because it was short is unusable."""
    verdict = InterruptionClassifier().classify(transcript=word, seconds=0.18)

    assert verdict.interrupts is True


def test_a_stop_word_inside_a_short_phrase_still_stops_her():
    verdict = InterruptionClassifier().classify(
        transcript="yeah but wait a second", seconds=0.9)

    assert verdict.interrupts is True


def test_a_sentence_is_never_a_backchannel():
    """"yeah, but actually check docker instead" starts with two backchannel
    words."""
    verdict = InterruptionClassifier().classify(
        transcript="yeah okay but check the docker containers", seconds=1.6)

    assert verdict.interrupts is True


def test_loud_agreement_over_the_top_of_her_is_a_request_to_stop():
    """"OKAY." said over her is not agreement. Volume carries that when the
    words do not."""
    verdict = InterruptionClassifier().classify(
        transcript="okay", seconds=0.3, energy_ratio=4.2)

    assert verdict.interrupts is True


def test_quiet_agreement_is_agreement():
    verdict = InterruptionClassifier().classify(
        transcript="okay", seconds=0.3, energy_ratio=1.1)

    assert verdict.resume is True


# ── the asymmetry ───────────────────────────────────────────────────────────

def test_energy_with_no_transcript_is_treated_as_a_real_interruption():
    """Failing to stop for someone genuinely talking is the intolerable
    failure; resuming after a false positive costs a short pause. The
    asymmetry runs the OPPOSITE way to the source gate, and deliberately."""
    verdict = InterruptionClassifier().classify(transcript="", seconds=0.4)

    assert verdict.interrupts is True


def test_an_unrecognised_short_utterance_stops_her():
    verdict = InterruptionClassifier().classify(transcript="hmmwhat", seconds=0.3)

    assert verdict.interrupts is True


# ── the closed set ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("text", ["mhm", "uh huh", "got it", "makes sense",
                                  "yeah yeah", "ok ok", "right"])
def test_recognised_acknowledgements(text):
    assert is_backchannel(text) is True


@pytest.mark.parametrize("text", ["no", "stop", "check docker", "",
                                  "yeah but check docker instead"])
def test_things_that_are_not_acknowledgements(text):
    assert is_backchannel(text) is False


def test_punctuation_and_case_do_not_matter():
    assert is_backchannel("Mhm.") is True
    assert is_backchannel("  OK!  ") is True


def test_normalisation_strips_everything_but_words():
    assert normalise("  Uh-huh...  ") == "uh huh"


# ── a backchannel is not a turn ─────────────────────────────────────────────

def test_a_backchannel_asks_her_to_resume_rather_than_answer():
    """§11: BACKCHANNEL != INTERRUPT, != RESPONSE, != MEMORY TURN."""
    verdict = InterruptionClassifier().classify(transcript="mhm", seconds=0.25)

    assert verdict.resume is True
    assert verdict.interrupts is False
    assert verdict.kind is Interruption.BACKCHANNEL


# ── config ──────────────────────────────────────────────────────────────────

def test_config_drives_the_thresholds():
    from unittest.mock import MagicMock

    cfg = MagicMock()
    cfg.audio.backchannel.max_backchannel_words = 5
    cfg.audio.backchannel.assertive_energy_ratio = 2.0

    c = from_config(cfg)

    assert c.max_backchannel_words == 5
    assert c.assertive_energy_ratio == 2.0


def test_a_bad_config_value_falls_back():
    from unittest.mock import MagicMock

    cfg = MagicMock()
    cfg.audio.backchannel.assertive_energy_ratio = "nonsense"

    assert from_config(cfg).assertive_energy_ratio == 3.0


# ── the resume path is actually wired in ────────────────────────────────────

ROOT_SRC = Path(__file__).resolve().parent.parent.parent
ASSISTANT_SRC = (ROOT_SRC / "backend" / "friday" / "assistant.py").read_text()
AUDIO_SRC = (ROOT_SRC / "backend" / "friday" / "audio.py").read_text()


def test_phrases_are_held_rather_than_dropped_while_the_verdict_is_pending():
    """Dropping them unconditionally is what made a grunt cost the rest of
    the answer."""
    body = ASSISTANT_SRC[ASSISTANT_SRC.index("def on_sentence"):]
    body = body[:body.index("\n            #", 10)]

    assert 'st["held"].append(s)' in body


def test_the_generation_is_not_cancelled_until_the_words_come_back():
    """Stopping audio is cheap to undo; cancelling the generation destroys the
    answer."""
    chain = ASSISTANT_SRC[ASSISTANT_SRC.index("def cancel_chain"):]
    chain = chain[:chain.index("def confirm_chain")]

    assert "cancel_generation" not in chain
    assert "interrupt()" in chain


def test_an_unjudgeable_interruption_is_treated_as_real():
    confirm = ASSISTANT_SRC[ASSISTANT_SRC.index("def confirm_chain"):]
    confirm = confirm[:confirm.index("\n            # ")] if "\n            # " in confirm else confirm[:900]

    assert "verdict is not None and verdict.resume" in confirm
    assert "cancel_generation" in confirm


def test_resuming_clears_the_barge_flag():
    """Otherwise the turn is recorded as interrupted and the grunt is promoted
    into the next command — which is how "mhm" gets answered."""
    body = ASSISTANT_SRC[ASSISTANT_SRC.index("def _resume_after_backchannel"):]
    body = body[:body.index("\n    def ", 10)]

    assert "monitor.reset_barge()" in body


def test_resuming_opens_a_new_speaker():
    """The old one was cut."""
    body = ASSISTANT_SRC[ASSISTANT_SRC.index("def _resume_after_backchannel"):]
    body = body[:body.index("\n    def ", 10)]

    assert 'st["spk"] = self.tts.say_stream()' in body


def test_a_resumed_reply_is_still_interruptible():
    """The old monitor stops watching the moment it fires. Being unable to
    stop her after one accidental "mhm" is worse than the bug being fixed."""
    body = ASSISTANT_SRC[ASSISTANT_SRC.index("def _resume_after_backchannel"):]
    body = body[:body.index("\n    def ", 10)]

    assert "self._make_monitor()" in body
    assert "replacement.start()" in body


def test_a_failed_resume_does_not_take_the_turn_down():
    body = ASSISTANT_SRC[ASSISTANT_SRC.index("def _resume_after_backchannel"):]
    body = body[:body.index("\n    def ", 10)]

    assert "except Exception" in body


def test_the_monitor_can_be_un_flagged():
    assert "def reset_barge" in AUDIO_SRC


def test_reset_clears_everything_the_caller_reads():
    import numpy as np

    from friday.audio import BargeMonitor

    monitor = BargeMonitor(sample_rate=16000, capture=False)
    monitor._confirm_barge()
    monitor.captured = np.zeros(4, dtype="float32")

    monitor.reset_barge()

    assert monitor.barged is False
    assert monitor.barged_event.is_set() is False
    assert monitor.barged_at is None
    assert monitor.captured is None


def test_the_classifier_falls_back_to_interrupting_when_it_cannot_judge():
    from unittest.mock import MagicMock

    from friday.assistant import Baymax

    stub = object.__new__(Baymax)
    stub._interruptions = None

    assert stub._classify_interruption(MagicMock()) is None


def test_a_failing_transcription_does_not_raise():
    from unittest.mock import MagicMock

    import numpy as np

    from friday.assistant import Baymax
    from friday_core.realtime.backchannel import InterruptionClassifier

    stub = object.__new__(Baymax)
    stub._interruptions = InterruptionClassifier()
    stub.cfg = MagicMock()
    stub.cfg.audio.sample_rate = 16000
    stub.stt = MagicMock(
        transcribe=lambda a: (_ for _ in ()).throw(RuntimeError("stt died")))
    monitor = MagicMock(wait_capture=lambda: np.zeros(8000, dtype="float32"))

    assert stub._classify_interruption(monitor) is None


def test_a_captured_backchannel_produces_a_resume_verdict():
    from unittest.mock import MagicMock

    import numpy as np

    from friday.assistant import Baymax
    from friday_core.realtime.backchannel import InterruptionClassifier

    stub = object.__new__(Baymax)
    stub._interruptions = InterruptionClassifier()
    stub.cfg = MagicMock()
    stub.cfg.audio.sample_rate = 16000
    stub.stt = MagicMock(transcribe=lambda a: "mhm")
    monitor = MagicMock(wait_capture=lambda: np.zeros(4000, dtype="float32"))

    assert stub._classify_interruption(monitor).resume is True


def test_the_shipped_config_has_the_thresholds():
    import yaml

    cfg = yaml.safe_load((ROOT_SRC / "backend" / "config.yaml").read_text())
    bc = cfg["audio"]["backchannel"]

    assert bc["max_backchannel_words"] >= 2
    assert bc["assertive_energy_ratio"] > 1.0


# ── what the recogniser actually produced ───────────────────────────────────

def test_real_recogniser_output_meets_both_bars():
    """P1.4.3's criterion against REAL STT rather than hand-written text.

    The hand-written corpus above scored perfectly and could not see the
    problem: whisper is unreliable on non-lexical vocalisations, because "mhm"
    and "uh huh" are not words. Measured, 42% of backchannels were read as
    interruptions — a system that stops talking every time you grunt at it.
    """
    sys.path.insert(0, str(ROOT / "tests"))
    from corpora.backchannels_heard import HEARD

    classifier = InterruptionClassifier()
    acknowledgements = [r for r in HEARD if r[2] == "backchannel"]
    interruptions = [r for r in HEARD if r[2] == "interruption"]

    stopped = [h for h, _s, _l in acknowledgements
               if classifier.classify(transcript=h, seconds=0.6).interrupts]
    caught = [h for h, _s, _l in interruptions
              if classifier.classify(transcript=h, seconds=0.8).interrupts]

    assert len(stopped) / len(acknowledgements) < 0.10, stopped
    assert len(caught) / len(interruptions) > 0.95


def test_a_mangled_acknowledgement_is_still_an_acknowledgement():
    """The specific mishearings, by name. 0.65 similarity was measured, not
    guessed: these land between 0.67 and 0.77, and no real command came within
    0.50."""
    for heard in ("yahe", "yap", "mmtom", "i see it"):
        assert is_backchannel(heard) is True, heard


def test_a_short_real_command_is_not_mistaken_for_a_grunt():
    """"louder" is 0.59s and one word — squarely inside the backchannel
    duration range, so any rule based on length alone would swallow it."""
    classifier = InterruptionClassifier()

    for command in ("louder", "check docker", "open spotify", "read it again"):
        assert classifier.classify(transcript=command, seconds=0.6).interrupts, command


def test_the_fuzzy_threshold_has_room_on_both_sides():
    import difflib

    from friday_core.realtime.backchannel import FUZZY_MATCH, _BACKCHANNELS

    def closest(text):
        return max(difflib.SequenceMatcher(None, text, k).ratio()
                   for k in _BACKCHANNELS)

    assert closest("yap") >= FUZZY_MATCH
    assert closest("wait") < FUZZY_MATCH
    assert closest("louder") < FUZZY_MATCH


def test_a_stop_word_is_never_overruled_by_a_fuzzy_match():
    """They transcribed perfectly — 12 of 12 — and are checked first."""
    classifier = InterruptionClassifier()

    assert classifier.classify(transcript="no stop", seconds=0.7).interrupts
    assert classifier.classify(transcript="wait", seconds=0.5).interrupts
