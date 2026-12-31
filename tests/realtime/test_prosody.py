"""P1.2.5 — the half of what you said that transcription throws away.

Added after reading OpenAI's GPT-Live write-up (DECISION-8). Their central
claim is that an end-to-end speech model keeps tone and rhythm that a cascade
destroys at the transcription step, and they are right: whisper returns words.
It does not return that you trailed off, that your pitch rose at the end, or
that the last syllable stretched — which are the strongest end-of-turn cues
human listeners use.

We cannot keep them for free. We do not have to throw them away either: the
waveform is right there in `record_utterance`, used once for transcription and
then discarded. Everything here runs on that array, on the CPU, in numpy.

The canonical case the turn detector exists for is:

    "I think first we should change the..."   [pause]   "...mobile architecture."

The words alone catch the first half (it ends on a determiner). The contour
catches the case the words CANNOT: someone who stops mid-thought on a complete
clause, still at full volume with the pitch going nowhere. Nobody ends a
sentence like that.

**Every test here is synthetic audio.** No model, no GPU, no sound card.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from friday_core.realtime.prosody import (  # noqa: E402
    MIN_VOICED_RATIO, Contour, Prosody, analyse, completeness)
from friday_core.realtime.turn_detector import (  # noqa: E402
    TurnDetector, TurnSignals)

SR = 16000


def voice(f0_start, f0_end, seconds=1.5, amp_start=0.3, amp_end=0.3):
    """A synthetic voiced sound: a swept fundamental plus two harmonics, so
    autocorrelation sees something genuinely periodic rather than a sine."""
    n = int(SR * seconds)
    f0 = np.linspace(f0_start, f0_end, n)
    phase = 2 * np.pi * np.cumsum(f0) / SR
    amp = np.linspace(amp_start, amp_end, n)
    signal = amp * (np.sin(phase) + 0.5 * np.sin(2 * phase)
                    + 0.25 * np.sin(3 * phase))
    return signal.astype("float32")


# ── reading the contour ─────────────────────────────────────────────────────

def test_a_falling_trailing_off_ending_reads_as_finished():
    """Pitch down, energy down. This is what the end of a sentence sounds
    like, in every language with intonation."""
    prosody = analyse(voice(180, 110, amp_start=0.35, amp_end=0.05), SR)

    assert prosody.contour is Contour.FALLING
    assert prosody.energy_decay < 0.8
    assert completeness(prosody)[0] >= 0.85


def test_flat_pitch_at_full_volume_reads_as_mid_thought():
    """The case the WORDS cannot catch: a grammatically complete clause that
    the speaker has not finished saying."""
    prosody = analyse(voice(150, 150), SR)

    assert prosody.contour is Contour.FLAT
    assert prosody.energy_decay > 0.85
    probability, reason = completeness(prosody)
    assert probability <= 0.25
    assert "mid-thought" in reason


def test_a_rising_ending_is_reported_as_genuinely_ambiguous():
    """In English a final rise is a question (an ending) OR a list
    continuation (not one), and the two are indistinguishable from contour
    alone. Claiming either would be inventing information."""
    prosody = analyse(voice(120, 190), SR)

    assert prosody.contour is Contour.RISING
    probability, reason = completeness(prosody)
    assert probability == 0.5
    assert "question, or more coming" in reason


def test_pitch_movement_is_measured_across_the_whole_tail():
    """The first version compared the medians of the tail's two halves, which
    spans only half the window — a clear fall measured as drift and came back
    FLAT."""
    prosody = analyse(voice(200, 120, amp_start=0.3, amp_end=0.1), SR)

    assert prosody.tail_semitones <= -2.0


def test_pitch_is_measured_in_semitones_not_hertz():
    """A 30Hz drop is a shrug for a low voice and a plummet for a high one. A
    threshold in Hz would behave differently for different people."""
    low = analyse(voice(110, 90, amp_start=0.3, amp_end=0.1), SR)
    high = analyse(voice(220, 180, amp_start=0.3, amp_end=0.1), SR)

    assert low.contour is high.contour
    assert abs(low.tail_semitones - high.tail_semitones) < 1.5


# ── refusing to read what is not there ──────────────────────────────────────

def test_silence_has_no_pitch_and_says_so():
    """A confident pitch reading off nothing is worse than no reading, because
    the detector would weigh it."""
    prosody = analyse(np.zeros(int(SR * 1.5), dtype="float32"), SR)

    assert prosody.contour is Contour.UNKNOWN
    assert prosody.median_f0 is None
    assert prosody.readable is False


def test_noise_has_no_pitch_either():
    noise = (np.random.RandomState(0).randn(int(SR * 1.5)) * 0.05).astype("float32")

    assert analyse(noise, SR).readable is False


def test_an_unreadable_contour_contributes_nothing():
    """0.5 is "no opinion" for the detector's blend. Half the utterances in a
    real conversation are too short or too quiet to read, and inventing a
    number for those would be worse than the stopwatch this improves on."""
    probability, reason = completeness(Prosody())

    assert probability == 0.5
    assert "not enough voiced audio" in reason


def test_a_clip_too_short_to_frame_is_not_read():
    assert analyse(np.zeros(64, dtype="float32"), SR).readable is False


def test_empty_audio_does_not_crash():
    assert analyse(np.zeros(0, dtype="float32"), SR).contour is Contour.UNKNOWN


def test_garbage_input_does_not_crash():
    """Prosody is an enrichment. A failure must cost the contour, never the
    turn."""
    assert analyse("not audio", SR).contour is Contour.UNKNOWN
    assert analyse(None, SR).contour is Contour.UNKNOWN


def test_stereo_audio_is_reduced_to_one_channel():
    mono = voice(180, 110, amp_start=0.35, amp_end=0.05)
    stereo = np.stack([mono, mono], axis=1)

    assert analyse(stereo, SR).contour is Contour.FALLING


# ── speaking rate ───────────────────────────────────────────────────────────

def test_the_rate_counts_syllables_not_frames():
    """Counting VOICED FRAMES per second was the first version and is not a
    rate at all: continuous voicing at a 20ms hop is 50 per second whatever
    the speaker does, so every utterance came back as "talking fast"."""
    steady = analyse(voice(150, 150), SR)

    assert steady.speech_rate < 10


def test_a_syllabic_envelope_produces_a_plausible_rate():
    """Amplitude modulated at 5Hz — five syllables a second, which is roughly
    conversational English."""
    n = int(SR * 2.0)
    phase = 2 * np.pi * np.cumsum(np.full(n, 150.0)) / SR
    envelope = 0.15 + 0.15 * (1 + np.sin(2 * np.pi * 5.0 * np.arange(n) / SR))
    audio = (envelope * (np.sin(phase) + 0.5 * np.sin(2 * phase))).astype("float32")

    rate = analyse(audio, SR).speech_rate

    assert 3.0 <= rate <= 8.0, rate


def test_pace_is_only_described_when_there_are_enough_syllables():
    """Three peaks is a rhythm; fewer is an accident. Without this guard a
    steady tone reads as "speaking slowly" because it has no peaks at all."""
    steady = analyse(voice(150, 150), SR)

    assert "slowly" not in steady.describe()


# ── what the model is told ──────────────────────────────────────────────────

def test_the_description_is_about_delivery_not_emotion():
    """"he trailed off" is observable. "he sounded frustrated" is a guess
    dressed as an observation, and this project has spent enough time on
    claims that arrived looking more certain than they were."""
    finished = analyse(voice(180, 110, amp_start=0.35, amp_end=0.05), SR)

    text = finished.describe()

    assert "finished the sentence cleanly" in text
    for guess in ("angry", "frustrated", "happy", "annoyed", "sad", "excited"):
        assert guess not in text


def test_an_unreadable_contour_describes_nothing():
    """Better to say nothing than to describe silence."""
    assert Prosody().describe() == ""


def test_a_mid_thought_contour_says_so():
    assert "mid-thought" in analyse(voice(150, 150), SR).describe()


# ── how the turn detector uses it ───────────────────────────────────────────

def _detector(**kw):
    kw.setdefault("prosody_weight", 0.25)
    return TurnDetector(**kw)


def test_a_mid_thought_contour_holds_back_a_decision_the_stopwatch_would_make():
    """The whole point. The words are complete, the pause is long — and the
    speaker is audibly not finished."""
    signals = dict(transcript="i think we should change the mobile architecture",
                   silence_seconds=0.9, speech_seconds=3.0, vad_active=False)
    without = _detector().decide(TurnSignals(**signals))
    with_contour = _detector().decide(TurnSignals(
        **signals, prosody=analyse(voice(150, 150), SR)))

    assert with_contour.probability < without.probability


def test_a_finished_contour_brings_a_decision_forward():
    signals = dict(transcript="check the docker containers",
                   silence_seconds=0.5, speech_seconds=2.0, vad_active=False)
    without = _detector().decide(TurnSignals(**signals))
    with_contour = _detector().decide(TurnSignals(
        **signals, prosody=analyse(voice(180, 110, amp_start=0.35,
                                         amp_end=0.05), SR)))

    assert with_contour.probability > without.probability


def test_the_contour_cannot_overrule_the_words_on_its_own():
    """Blended, not substituted. A dangling determiner is a fact about
    English; a pitch estimate is a reading of a cheap autocorrelation."""
    decision = _detector().decide(TurnSignals(
        transcript="i think first we should change the",
        silence_seconds=0.9, speech_seconds=3.0,
        prosody=analyse(voice(180, 110, amp_start=0.35, amp_end=0.05), SR)))

    assert decision.commit is False


def test_an_unreadable_contour_changes_nothing_at_all():
    """It must degrade to exactly the previous behaviour, not to a guess."""
    signals = dict(transcript="check the docker containers",
                   silence_seconds=0.5, speech_seconds=2.0, vad_active=False)
    without = _detector().decide(TurnSignals(**signals))
    with_silence = _detector().decide(TurnSignals(
        **signals, prosody=analyse(np.zeros(int(SR), dtype="float32"), SR)))

    assert with_silence.probability == without.probability


def test_no_prosody_at_all_changes_nothing():
    signals = dict(transcript="check the docker containers",
                   silence_seconds=0.5, speech_seconds=2.0, vad_active=False)

    assert _detector().decide(TurnSignals(**signals)).probability == \
        _detector().decide(TurnSignals(**signals, prosody=None)).probability


def test_the_decision_records_what_the_contour_said():
    """A blended number nobody can decompose is a number nobody can debug."""
    decision = _detector().decide(TurnSignals(
        transcript="check the docker containers", silence_seconds=0.5,
        speech_seconds=2.0,
        prosody=analyse(voice(150, 150), SR)))

    assert decision.prosody is not None
    assert "mid-thought" in decision.reason


def test_a_broken_prosody_object_cannot_end_a_turn():
    class Exploding:
        @property
        def readable(self):
            raise RuntimeError("boom")

    decision = _detector().decide(TurnSignals(
        transcript="check the docker containers", silence_seconds=0.5,
        speech_seconds=2.0, prosody=Exploding()))

    assert decision.prosody is None


def test_the_ceiling_still_wins():
    """Someone who trails off and never finishes must still get an answer."""
    decision = _detector(max_wait_seconds=3.0).decide(TurnSignals(
        transcript="i was going to ask about the",
        silence_seconds=3.5, speech_seconds=5.0,
        prosody=analyse(voice(150, 150), SR)))

    assert decision.commit is True
    assert decision.forced is True


# ── the microphone reads it, cheaply ────────────────────────────────────────

AUDIO_SRC = (ROOT / "backend" / "friday" / "audio.py").read_text()


def test_the_contour_is_only_read_once_a_pause_has_started():
    """Reading it every 32ms frame would burn CPU in the one loop that has to
    keep up with real time, for a number nobody is about to use."""
    body = AUDIO_SRC[AUDIO_SRC.index("if pending_silence is not None:"):]
    body = body[:body.index("if decision.commit")]

    assert "self._read_prosody(frames)" in body


def test_the_reading_is_cached_per_pause():
    """The contour of the last half second does not change while nobody is
    talking."""
    body = AUDIO_SRC[AUDIO_SRC.index("def _read_prosody"):]
    body = body[:body.index("\n    # ", 10)]

    assert "self._prosody_at == count" in body


def test_the_cache_is_cleared_between_utterances():
    """Otherwise the second utterance is judged on the first one's contour."""
    assert "self._prosody, self._prosody_at = None, -1" in AUDIO_SRC


def test_a_failed_reading_never_ends_a_turn():
    body = AUDIO_SRC[AUDIO_SRC.index("def _read_prosody"):]
    body = body[:body.index("\n    # ", 10)]

    assert "except Exception" in body


def test_it_can_be_turned_off():
    body = AUDIO_SRC[AUDIO_SRC.index("def _read_prosody"):]
    body = body[:body.index("\n    # ", 10)]

    assert "not self.prosody_enabled" in body


# ── the corpus faster-whisper actually produced ─────────────────────────────

def test_the_real_transcripts_endpoint_correctly():
    """P1.2.3's acceptance criterion against REAL recogniser output.

    The transcript corpus written for P1.2.3 used clean hand-written text and
    scored perfectly. The same sentences through kokoro and faster-whisper
    scored 27%, because whisper punctuates a trailing-off sentence as though
    it were finished. This is that output, captured, so the regression cannot
    return without a GPU.
    """
    sys.path.insert(0, str(ROOT / "tests"))
    from corpora.endpoints import REAL_TRANSCRIPTS

    detector = TurnDetector()
    false_endpoints, missed = [], []
    for heard, label in REAL_TRANSCRIPTS:
        decision = detector.decide(TurnSignals(
            transcript=heard, silence_seconds=0.6, speech_seconds=2.0,
            vad_active=False))
        if label == "incomplete" and decision.commit:
            false_endpoints.append(heard)
        if label == "complete" and not decision.commit:
            missed.append(heard)

    incomplete = len([r for r in REAL_TRANSCRIPTS if r[1] == "incomplete"])
    rate = len(false_endpoints) / incomplete
    assert rate < 0.05, f"{rate:.0%} false endpoints: {false_endpoints}"
    assert not missed, f"missed real endings: {missed}"


def test_the_corpus_is_big_enough_for_the_criterion():
    sys.path.insert(0, str(ROOT / "tests"))
    from corpora.endpoints import REAL_TRANSCRIPTS

    assert len(REAL_TRANSCRIPTS) >= 30


def test_the_corpus_carries_the_punctuation_that_caused_the_bug():
    """A corpus without it tests the wrong thing, which is exactly what
    happened the first time."""
    sys.path.insert(0, str(ROOT / "tests"))
    from corpora.endpoints import REAL_TRANSCRIPTS

    punctuated = [t for t, label in REAL_TRANSCRIPTS
                  if label == "incomplete" and t.rstrip().endswith((".", "?"))]
    assert len(punctuated) >= 8
