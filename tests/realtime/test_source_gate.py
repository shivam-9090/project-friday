"""P1.2.4 — telling FRIDAY's voice from yours.

Acceptance criterion from plan.exucation.md:

    with speakers at normal volume and no headphones, a 5-minute session
    produces zero self-transcriptions. This has bitten before (the
    BargeMonitor incidents); the acceptance bar is zero, not "rare".

Zero is the bar because the failure compounds. One self-transcription becomes
a turn, which produces a reply, which is heard, which becomes a turn — and
this project has watched exactly that happen, complete with "[heard] opening
youtube for you" and a cascade of fallbacks answering fallbacks.

The genuinely hard constraint is that muting during playback is not allowed.
Full duplex means listening WHILE speaking; a gate that goes deaf would stop
self-echo perfectly and destroy barge-in with it. So these tests check both
directions: her voice never gets through, and yours always does.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT / "backend"))
sys.path.append(str(ROOT))

from friday_core.realtime.source_gate import (  # noqa: E402
    GateDecision, Source, SourceGate, _overlap, from_config)


def _gate(**kwargs) -> SourceGate:
    return SourceGate(**kwargs)


# ── her own voice never gets through ────────────────────────────────────────

def test_her_reply_heard_back_mid_sentence_is_rejected():
    """The live incident: she says "opening youtube for you" and hears it."""
    gate = _gate()
    now = time.time()
    gate.playback_started("opening youtube for you", at=now)

    decision = gate.classify(transcript="opening youtube for you",
                             captured_at=now + 0.4, energy_ratio=1.0)

    assert decision.source is Source.SELF
    assert decision.accept is False


def test_a_fragment_of_a_long_reply_is_still_recognised_as_hers():
    """Echo is usually partial. A symmetric similarity measure would score
    this low precisely when it matters most."""
    gate = _gate()
    now = time.time()
    gate.playback_started(
        "the backend is healthy, but redis restarted about two minutes ago "
        "and i am checking why", at=now)

    decision = gate.classify(transcript="redis restarted",
                             captured_at=now + 0.5, energy_ratio=1.1)

    assert decision.source is Source.SELF


def test_the_echo_tail_after_she_stops_is_still_hers():
    """Speaker decay and reverb outlast the playback call."""
    gate = _gate(echo_tail_seconds=0.8)
    now = time.time()
    gate.playback_started("docker is healthy", at=now - 2.0)
    gate.playback_stopped(at=now - 0.3)

    decision = gate.classify(transcript="docker is healthy", captured_at=now)

    assert decision.source is Source.SELF
    assert "echo tail" in decision.reason


def test_room_noise_during_playback_is_not_a_user_turn():
    """The BargeMonitor false-trigger: noise at echo level, no words."""
    gate = _gate()
    now = time.time()
    gate.playback_started("checking that for you", at=now)

    decision = gate.classify(transcript="", captured_at=now + 0.2,
                             energy_ratio=1.2)

    assert decision.accept is False


def test_ambiguity_resolves_against_accepting():
    """No energy evidence and no text match, mid-playback. One self-echo can
    start a loop that talks over the user indefinitely; a lost interjection
    can simply be repeated."""
    gate = _gate()
    now = time.time()
    gate.playback_started("something", at=now)

    decision = gate.classify(transcript="unrelated words", captured_at=now + 0.1)

    assert decision.source is Source.UNCERTAIN
    assert decision.accept is False


# ── your voice always gets through ──────────────────────────────────────────

def test_a_proven_barge_in_is_never_second_guessed():
    """The monitor has already established the user's voice rose above her
    own. Re-judging it here is how a real interruption gets eaten."""
    gate = _gate()
    now = time.time()
    gate.playback_started("the backend is healthy and redis", at=now)

    decision = gate.classify(transcript="the backend is healthy",
                             captured_at=now + 0.2, energy_ratio=0.5,
                             proven_barge_in=True)

    assert decision.source is Source.USER


def test_talking_over_her_loudly_is_accepted():
    gate = _gate(barge_energy_ratio=2.3)
    now = time.time()
    gate.playback_started("the service appears healthy and i also checked",
                          at=now)

    decision = gate.classify(transcript="no stop check docker",
                             captured_at=now + 0.3, energy_ratio=4.0)

    assert decision.source is Source.USER
    assert "her echo baseline" in decision.reason


def test_speaking_right_after_she_stops_is_accepted_when_the_words_differ():
    """A fast follow-up must not be eaten by the echo tail."""
    gate = _gate(echo_tail_seconds=0.8)
    now = time.time()
    gate.playback_started("docker is healthy", at=now - 2.0)
    gate.playback_stopped(at=now - 0.3)

    decision = gate.classify(transcript="okay now check redis", captured_at=now)

    assert decision.source is Source.USER


def test_speech_while_she_is_silent_is_always_accepted():
    gate = _gate()

    assert gate.classify(transcript="what time is it").source is Source.USER


def test_an_old_reply_does_not_gate_a_later_turn():
    """Her memory of what she said must not make similar user speech
    unusable minutes later — the earlier echo filter had exactly this
    problem, eating real commands that reused her words."""
    gate = _gate()
    now = time.time()
    gate.playback_started("check whether docker is running", at=now - 30)
    gate.playback_stopped(at=now - 28)

    decision = gate.classify(transcript="check whether docker is running",
                             captured_at=now)

    assert decision.source is Source.USER


# ── full duplex is preserved ────────────────────────────────────────────────

def test_the_gate_never_simply_mutes_during_playback():
    """A gate that rejects everything mid-playback would stop self-echo
    perfectly and destroy barge-in with it."""
    gate = _gate()
    now = time.time()
    gate.playback_started("a long reply she is in the middle of", at=now)

    loud = gate.classify(transcript="wait stop", captured_at=now + 0.2,
                         energy_ratio=5.0)
    proven = gate.classify(transcript="wait stop", captured_at=now + 0.2,
                           proven_barge_in=True)

    assert loud.accept is True
    assert proven.accept is True


# ── playback bookkeeping ────────────────────────────────────────────────────

def test_speaking_state_tracks_playback():
    gate = _gate()
    now = time.time()

    assert gate.is_speaking(now) is False
    gate.playback_started("hello", at=now)
    assert gate.is_speaking(now + 0.5) is True
    gate.playback_stopped(at=now + 1.0)
    assert gate.is_speaking(now + 1.5) is False


def test_stopping_without_starting_is_harmless():
    gate = _gate()
    gate.playback_stopped()          # must not raise


def test_overlapping_windows_do_not_confuse_the_gate():
    """Two replies close together, the second starting before the first is
    marked stopped."""
    gate = _gate()
    now = time.time()
    gate.playback_started("first reply", at=now)
    gate.playback_started("second reply", at=now + 0.1)
    gate.playback_stopped(at=now + 0.5)

    assert gate.is_speaking(now + 0.3) is True


def test_old_windows_are_forgotten():
    gate = _gate()
    gate.memory_seconds = 0.05
    gate.playback_started("ancient", at=time.time() - 10)
    gate.playback_stopped(at=time.time() - 9)

    gate.playback_started("recent")

    assert "ancient" not in gate.spoken_text_around(time.time())


# ── the overlap measure ─────────────────────────────────────────────────────

def test_overlap_is_directional():
    """"Did SHE say this?", not "are these similar?". A short echo fragment of
    a long reply must score high."""
    assert _overlap("redis restarted", "the backend is healthy but redis "
                                       "restarted two minutes ago") == 1.0


def test_unrelated_text_does_not_overlap():
    assert _overlap("open spotify", "the backend is healthy") == 0.0


def test_empty_text_never_overlaps():
    assert _overlap("", "anything") == 0.0
    assert _overlap("anything", "") == 0.0


# ── config ──────────────────────────────────────────────────────────────────

def test_config_drives_the_thresholds():
    cfg = MagicMock()
    cfg.audio.source_gate.echo_tail_seconds = 1.5
    cfg.audio.source_gate.barge_energy_ratio = 3.0
    cfg.audio.source_gate.echo_overlap = 0.7

    gate = from_config(cfg)

    assert gate.echo_tail_seconds == 1.5
    assert gate.barge_energy_ratio == 3.0


def test_a_bad_config_value_falls_back():
    cfg = MagicMock()
    cfg.audio.source_gate.echo_tail_seconds = "nonsense"

    assert from_config(cfg).echo_tail_seconds == 0.8


# ── the zero bar, as a scenario ─────────────────────────────────────────────

def test_a_full_reply_cycle_produces_no_self_transcription():
    """Her speaking, the mic hearing every word of it, and nothing being
    accepted as a user turn."""
    gate = _gate()
    now = time.time()
    reply = "the backend is healthy but redis restarted about two minutes ago"
    gate.playback_started(reply, at=now)

    # the mic picks up her own words, in fragments, throughout
    fragments = ["the backend", "the backend is healthy", "is healthy but redis",
                 "redis restarted", "restarted about two minutes ago"]
    accepted = [
        f for i, f in enumerate(fragments)
        if gate.classify(transcript=f, captured_at=now + 0.2 * i,
                         energy_ratio=1.0).accept
    ]
    gate.playback_stopped(at=now + 1.2)
    # and the tail after she stops
    accepted += [
        f for f in ("redis restarted", "")
        if gate.classify(transcript=f, captured_at=now + 1.4,
                         energy_ratio=1.0).accept
    ]

    assert accepted == [], f"self-transcriptions accepted: {accepted}"


def test_the_user_interrupting_that_same_reply_still_gets_through():
    """The other half of the bar: rejecting everything would also pass the
    test above."""
    gate = _gate()
    now = time.time()
    gate.playback_started("the backend is healthy but redis restarted", at=now)

    decision = gate.classify(transcript="no wait check docker instead",
                             captured_at=now + 0.6, energy_ratio=3.5)

    assert decision.accept is True


# ── the gate is actually wired in ───────────────────────────────────────────

def test_the_voice_loop_tells_the_gate_when_she_speaks():
    """A gate that is never told about playback classifies everything as the
    user and is decorative."""
    source = (ROOT / "backend" / "friday" / "assistant.py").read_text()

    assert "_gate.playback_started(s)" in source, (
        "the gate is not told the words as they are produced")
    assert "_gate.playback_stopped()" in source


def test_the_gate_is_consulted_before_the_text_heuristics():
    """Leading with text overlap is why the old filter needed a 5-second
    window and still let echoes through — by then you have already
    transcribed your own voice and are guessing."""
    source = (ROOT / "backend" / "friday" / "assistant.py").read_text()
    body = source[source.index("def _should_ignore"):]
    body = body[:body.index("\n    def ", 10)]

    gate_at = body.index("source gate:")
    overlap_at = body.index("self._last_reply and")
    assert gate_at < overlap_at, "the text heuristic runs before the gate"


def test_a_proven_barge_in_bypasses_the_gate_entirely():
    """from_barge returns before the gate is consulted, because the monitor
    has already established whose voice it was."""
    source = (ROOT / "backend" / "friday" / "assistant.py").read_text()
    body = source[source.index("def _should_ignore"):]
    body = body[:body.index("\n    def ", 10)]

    assert body.index("if from_barge:") < body.index("source gate:")


def test_the_gate_never_imposes_an_attribute_requirement():
    """Reading self._source_gate directly broke every harness that builds a
    Baymax with object.__new__ — the same way reading self.model did when the
    span instrumentation landed."""
    source = (ROOT / "backend" / "friday" / "assistant.py").read_text()

    assert "self._source_gate.playback" not in source
    assert 'getattr(self, "_source_gate", None)' in source


def test_the_shipped_config_enables_gating():
    from friday import config

    cfg = config.load(str(ROOT / "backend" / "config.yaml"))
    gate = from_config(cfg)

    assert gate.echo_tail_seconds > 0
    assert gate.barge_energy_ratio > 1.0


# ── the deafness bug ────────────────────────────────────────────────────────

def test_stopping_closes_every_open_window_not_just_the_last():
    """`_stream_speak` opens one window before synthesis begins and one for
    each phrase as it is produced, then calls playback_stopped ONCE in its
    finally. Closing only the most recent left N-1 windows open forever.

    Live, that was total deafness after the first reply: "can you open
    youtube?", "hey friday" and "why didn't you answer me?" were all dropped
    with "captured while she was speaking" — the failure the gate exists to
    prevent, caused by the gate.
    """
    gate = _gate()
    now = time.time()
    gate.playback_started("", at=now)
    gate.playback_started("the backend is healthy,", at=now + 0.1)
    gate.playback_started("but redis restarted.", at=now + 0.2)

    gate.playback_stopped(at=now + 2.0)

    assert gate.is_speaking(now + 3.0) is False


def test_an_utterance_after_a_multi_phrase_reply_is_accepted():
    gate = _gate()
    now = time.time()
    gate.playback_started("", at=now)
    for i, phrase in enumerate(["hello boss.", "what's on your plate today?"]):
        gate.playback_started(phrase, at=now + 0.1 * i)
    gate.playback_stopped(at=now + 2.0)

    verdict = gate.classify(transcript="can you open youtube?",
                            captured_at=now + 5.0)

    assert verdict.accept is True


def test_a_window_nobody_ever_closed_stops_counting():
    """A bookkeeping failure must not silence her permanently. Nothing she
    says takes a minute, and the cost of being wrong in this direction is
    going deaf."""
    gate = _gate()
    now = time.time()
    gate.playback_started("something", at=now - 3600)

    assert gate.is_speaking(now) is False
    assert gate.classify(transcript="hey friday", captured_at=now).accept is True


def test_a_window_that_is_genuinely_open_still_counts():
    gate = _gate()
    now = time.time()
    gate.playback_started("mid sentence", at=now - 1.0)

    assert gate.is_speaking(now) is True


def test_the_gate_is_told_when_the_audio_was_captured_not_when_it_is_judged():
    """The echo tail is 0.8 seconds and classification happens AFTER
    recording and transcription, so passing "now" meant the tail had always
    expired by the time it was checked.

    Live: she said "you're shivam, boss.", the microphone heard "you're
    shivin", and it was accepted as a user turn — so she answered her own
    reply. Same audio, same words, judged at the right moment: rejected.
    """
    gate = _gate()
    now = time.time()
    gate.playback_started("you're shivam, boss.", at=now - 1.5)
    gate.playback_stopped(at=now - 1.0)

    at_capture = gate.classify(transcript="you're shivin", captured_at=now - 0.9)
    at_judgement = gate.classify(transcript="you're shivin", captured_at=now)

    assert at_capture.source is Source.SELF
    assert at_judgement.source is Source.USER      # what the bug looked like


def test_the_voice_loop_records_when_the_utterance_ended():
    source = (ROOT / "backend" / "friday" / "assistant.py").read_text()

    assert "self._captured_at = time.time()" in source
    assert 'captured_at=getattr(self, "_captured_at", None)' in source


def test_a_missing_capture_time_falls_back_to_now_rather_than_crashing():
    """Harnesses build the assistant with object.__new__, and a gate that
    raised on a missing attribute would take the turn down."""
    gate = _gate()

    assert gate.classify(transcript="hello", captured_at=None).source is Source.USER
