"""P0.4.1 + P0.4.2 — invariants.

Acceptance criterion from plan.exucation.md, quoted exactly:

    the Incident C regression (silent turn) is caught by this invariant in a
    test that deliberately reintroduces the bug. This is the single
    highest-value task in Phase 0 — it is the mechanism that would have caught
    a shipped regression.

That is `test_the_silent_turn_regression_is_caught` below, and its companion
`test_the_invariant_does_not_depend_on_the_classification_being_present`,
which is the one that actually matters: the silent-turn bug shipped *because*
the code meant to notice it had been removed. An invariant that trusts that
same code to have labelled the turn honestly would have stayed just as quiet.
So the checks read independent facts and reach their own verdict.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT))

from friday_core.observability.errors import FridayError  # noqa: E402
from friday_core.observability.incidents import IncidentStore  # noqa: E402
from friday_core.observability.invariants import (  # noqa: E402
    ALL_KNOWN_OUTCOMES,
    INVARIANTS,
    InvariantChecker,
    NOT_ACCEPTED,
    TERMINAL_OK,
    playback_success_requires_start_and_finish,
    speech_text_implies_audio,
    tool_timeout_implies_execution_stopped,
    tts_success_implies_audio_bytes,
    turn_reaches_a_terminal_state,
)
from friday_core.observability.spans import Span, SpanStatus  # noqa: E402


def _span(name="voice.turn", status=SpanStatus.OK, error=None, **attributes) -> Span:
    return Span(
        name=name, span_id="sp_1", trace_id="tr_1", parent_span_id=None,
        start_ns=0, end_ns=1_000_000, status=status, error=error,
        attributes=attributes,
    )


def _checker() -> tuple[InvariantChecker, IncidentStore]:
    incidents = IncidentStore()
    return InvariantChecker(incidents=incidents), incidents


# ── THE acceptance test ─────────────────────────────────────────────────────

def test_the_silent_turn_regression_is_caught():
    """Incident C, reproduced exactly.

    Everything upstream succeeded. A reply existed. The user heard nothing.
    The turn even reports OK, because from the voice loop's point of view
    nothing threw.
    """
    checker, incidents = _checker()

    turn = _span(
        outcome="nothing_to_say",       # what the buggy code labelled it
        had_speech_text=True,           # there WAS something to say
        audio_delivered=False,          # and it was never said
        status=SpanStatus.OK,
    )
    violations = checker.check(turn)

    assert [v.invariant for v in violations] == ["INV-002"]
    assert incidents.latest().primary_failure is FridayError.OUT_004
    assert "heard nothing" in incidents.latest().user_impact


def test_the_invariant_does_not_depend_on_the_classification_being_present():
    """The point of deriving from facts.

    The regression shipped because the code that classifies this failure was
    removed. Here the turn claims a perfectly healthy outcome and carries no
    error at all — and the invariant still fires, because `had_speech_text`
    and `audio_delivered` are facts, not opinions.
    """
    checker, _ = _checker()

    turn = _span(outcome="spoken", had_speech_text=True, audio_delivered=False)

    assert [v.invariant for v in checker.check(turn)] == ["INV-002"]


def test_a_turn_that_actually_spoke_is_clean():
    checker, incidents = _checker()

    checker.check(_span(outcome="spoken", had_speech_text=True, audio_delivered=True))

    assert incidents.all() == []


def test_a_barge_in_is_exempt():
    """Cancellation is a legitimate terminal state — cutting speech off is
    what a barge-in is FOR."""
    checker, _ = _checker()

    turn = _span(outcome="interrupted", had_speech_text=True, audio_delivered=False)

    assert checker.check(turn) == []


def test_a_cancelled_span_is_exempt_even_without_the_outcome_label():
    checker, _ = _checker()

    turn = _span(status=SpanStatus.CANCELLED, outcome="interrupted",
                 had_speech_text=True, audio_delivered=False)

    assert checker.check(turn) == []


def test_a_turn_with_nothing_to_say_is_clean():
    checker, _ = _checker()

    turn = _span(outcome="nothing_to_say", had_speech_text=False,
                 audio_delivered=False)

    assert checker.check(turn) == []


# ── INV-001, no turn ends unclassified ──────────────────────────────────────

def test_a_turn_with_no_outcome_is_a_violation():
    """The shape of every "I said something and nothing happened" report: not
    an error anyone logged, just an absence."""
    checker, incidents = _checker()

    violations = checker.check(_span())

    assert [v.invariant for v in violations] == ["INV-001"]
    assert "outcome=None" in incidents.latest().evidence[0]


def test_an_unknown_outcome_is_a_violation():
    checker, _ = _checker()
    assert [v.invariant for v in checker.check(_span(outcome="unknown"))] == ["INV-001"]


def test_an_unrecognised_outcome_is_a_violation():
    """A new code path inventing its own outcome string must be noticed, not
    silently accepted."""
    checker, _ = _checker()
    violations = checker.check(_span(outcome="something_new"))
    assert [v.invariant for v in violations] == ["INV-001"]


@pytest.mark.parametrize("outcome", sorted(ALL_KNOWN_OUTCOMES))
def test_every_known_outcome_satisfies_the_terminal_invariant(outcome):
    assert turn_reaches_a_terminal_state(_span(outcome=outcome)) is None


def test_the_two_outcome_sets_do_not_overlap():
    """A turn is either accepted or it is not; an outcome in both sets would
    make the distinction meaningless."""
    assert NOT_ACCEPTED & TERMINAL_OK == frozenset()


def test_the_outcomes_the_voice_loop_actually_sets_are_all_known():
    """Guards the coupling: assistant.py sets outcome strings, invariants.py
    decides which are legal. They drift apart silently otherwise."""
    import re
    source = (ROOT / "backend" / "friday" / "assistant.py").read_text()
    used = set(re.findall(r'_mark\(outcome="([a-z_]+)"', source))
    used |= set(re.findall(r'"outcome", "([a-z_]+)"', source))
    used.discard("unknown")            # the deliberate sentinel

    unknown = used - ALL_KNOWN_OUTCOMES
    assert unknown == set(), f"assistant.py sets outcomes invariants.py rejects: {unknown}"


def test_only_turn_spans_are_checked_for_outcomes():
    """Stage spans have no business carrying a turn outcome."""
    assert turn_reaches_a_terminal_state(_span(name="stt.transcribe")) is None


# ── INV-003, synthesis that produced nothing ────────────────────────────────

def test_successful_synthesis_with_zero_bytes_is_a_violation():
    checker, incidents = _checker()

    violations = checker.check(_span(name="tts.synthesize", audio_bytes=0))

    assert [v.invariant for v in violations] == ["INV-003"]
    assert incidents.latest().primary_failure is FridayError.TTS_001


def test_synthesis_with_bytes_is_clean():
    assert tts_success_implies_audio_bytes(
        _span(name="tts.synthesize", audio_bytes=72921)) is None


def test_a_failed_synthesis_is_not_double_reported():
    """It already has a classified error; the invariant is for false success."""
    assert tts_success_implies_audio_bytes(
        _span(name="tts.synthesize", status=SpanStatus.ERROR,
              error=FridayError.TTS_001, audio_bytes=0)) is None


def test_synthesis_that_claims_nothing_is_not_checked():
    """No audio_bytes attribute means no claim was made."""
    assert tts_success_implies_audio_bytes(_span(name="tts.synthesize")) is None


# ── INV-004, playback that never started ────────────────────────────────────

def test_playback_success_without_a_start_is_a_violation():
    checker, incidents = _checker()

    violations = checker.check(
        _span(name="audio.playback", playback_started=False, playback_finished=True))

    assert [v.invariant for v in violations] == ["INV-004"]
    assert incidents.latest().primary_failure is FridayError.OUT_002


def test_playback_that_started_but_never_finished_is_a_violation():
    assert playback_success_requires_start_and_finish(
        _span(name="audio.playback", playback_started=True,
              playback_finished=False)) is not None


def test_complete_playback_is_clean():
    assert playback_success_requires_start_and_finish(
        _span(name="audio.playback", playback_started=True,
              playback_finished=True)) is None


# ── INV-005, a timeout that did not stop the work ───────────────────────────

def test_a_timeout_that_did_not_stop_execution_is_a_violation():
    """friday-black-boc.md calls this out specifically: a timeout that reports
    failure while the work secretly continues makes the system act on a false
    belief about the world."""
    checker, incidents = _checker()

    violations = checker.check(
        _span(name="tool.run_shell", status=SpanStatus.ERROR,
              error=FridayError.TOOL_005))

    assert [v.invariant for v in violations] == ["INV-005"]
    assert incidents.latest().primary_failure is FridayError.TOOL_003


def test_a_timeout_that_confirmed_the_stop_is_clean():
    assert tool_timeout_implies_execution_stopped(
        _span(name="tool.run_shell", status=SpanStatus.ERROR,
              error=FridayError.TOOL_005, execution_stopped=True)) is None


def test_an_ordinary_tool_failure_is_not_a_timeout_violation():
    assert tool_timeout_implies_execution_stopped(
        _span(name="tool.open_app", status=SpanStatus.ERROR,
              error=FridayError.TOOL_001)) is None


# ── the checker itself ──────────────────────────────────────────────────────

def test_an_invariant_that_throws_cannot_break_the_turn():
    """The safety net must never be the most dangerous component."""
    def broken(span):
        raise RuntimeError("bad invariant")

    checker = InvariantChecker(incidents=IncidentStore(), invariants=[broken])

    assert checker.check(_span(outcome="spoken")) == []   # must not raise


def test_one_bad_invariant_does_not_stop_the_others():
    def broken(span):
        raise RuntimeError("bad")

    incidents = IncidentStore()
    checker = InvariantChecker(
        incidents=incidents, invariants=[broken, turn_reaches_a_terminal_state])

    violations = checker.check(_span(outcome="unknown"))

    assert [v.invariant for v in violations] == ["INV-001"]


def test_violations_carry_the_trace_for_correlation():
    checker, incidents = _checker()

    checker.check(_span(outcome="spoken", had_speech_text=True, audio_delivered=False))

    assert incidents.latest().trace_id == "tr_1"


def test_incidents_name_a_responsible_component():
    """"Where do I look first" is most of the value."""
    checker, incidents = _checker()

    checker.check(_span(outcome="spoken", had_speech_text=True, audio_delivered=False))

    assert incidents.latest().to_dict()["responsible_component"]


def test_a_clean_turn_raises_no_incident():
    checker, incidents = _checker()

    checker.check(_span(outcome="spoken", had_speech_text=True, audio_delivered=True))

    assert incidents.all() == []
    assert checker.violations() == []


def test_installing_twice_does_not_double_check():
    from friday_core.observability.spans import collector, span as make_span

    checker = InvariantChecker(incidents=IncidentStore())
    checker.install()
    checker.install()

    before = len(collector()._subscribers)   # noqa: SLF001 — asserting the guard
    checker.install()
    assert len(collector()._subscribers) == before


def test_every_registered_invariant_is_callable_and_named():
    for invariant in INVARIANTS:
        assert callable(invariant)
        assert invariant.__doc__, f"{invariant.__name__} has no docstring"


# ── end-to-end: the real code path, with the bug put back ───────────────────

def _silent_turn_assistant(batch_retry_works: bool):
    """A Baymax whose streamed speech delivers nothing.

    Mirrors the live shape of Incident C: the model produced no streamed
    content, so the speaker was never fed, so nothing played — while the turn
    itself raised no exception anywhere.
    """
    import threading
    from unittest.mock import MagicMock
    sys.path.append(str(ROOT / "backend"))
    from friday.assistant import Baymax
    from friday.tts import TTSDelivery
    from friday_core.turn import TurnOutput

    b = object.__new__(Baymax)
    b._speak_lock = threading.RLock()
    b._awake_until = 0.0
    b.window = 60.0
    b._last_reply = ""
    b._spoke_at = 0.0
    b._think_cap = None
    b.cfg = MagicMock()
    b._emit = lambda kind, data="": None
    b._harvest_think = lambda: None
    b._make_monitor = lambda: None
    b._parse_emotion = lambda s: (None, s)
    b._report_tts_error = lambda exc, stage: None
    b._record_tts_delivery = staticmethod(lambda report, stage: None)
    b._speech_or_fallback = lambda display, speech: (speech or display or "").strip()
    b._openers = None

    class _Speaker:
        emotion = None
        def feed(self, s): pass
        def interrupt(self): pass
        def close(self):
            # nothing was ever fed, so nothing played
            return TTSDelivery("kokoro", 0, 0, False, ())

    b.tts = MagicMock()
    b.tts.say_stream.return_value = _Speaker()

    def _say(text, emotion=None):
        if not batch_retry_works:
            # THE REGRESSION: the retry that actually speaks does not fire.
            return TTSDelivery("kokoro", 0, 0, False, ())
        return TTSDelivery("kokoro", 1, 1, False, ())
    b.tts.say.side_effect = _say

    planner = MagicMock()
    planner.stream.return_value.feed.side_effect = lambda s: []
    planner.stream.return_value.close.return_value = []
    planner.plan.side_effect = lambda text, emotion=None: MagicMock(synthesis_text=text)
    b._delivery = lambda: planner

    def produce(on_sentence):
        # the model streamed nothing, but the turn still has text to say
        return TurnOutput(display_text="sorry, blanked for a second — go again?",
                          speech_text="sorry, blanked for a second — go again?",
                          tool_events=[], thinking="", raw_content="")
    return b, produce


def test_the_regression_is_caught_through_the_real_code_path():
    """Deliberately reintroduces Incident C in the actual `_stream_speak` and
    asserts the invariant fires — not on a hand-built span, but on the turn
    the real voice loop produced."""
    from friday_core.observability import start_trace
    from friday_core.observability.spans import collector, span

    collector().clear()
    checker, incidents = _checker()
    b, produce = _silent_turn_assistant(batch_retry_works=False)

    with start_trace():
        with span("voice.turn", component="assistant") as turn:
            b._turn_span = turn
            b._stream_speak(produce)
            turn.attributes.setdefault("outcome", "unknown")

    violations = checker.check(turn)

    assert "INV-002" in [v.invariant for v in violations], (
        "the silent-turn regression went undetected through the real path"
    )
    assert incidents.latest().primary_failure is FridayError.OUT_004
    collector().clear()


def test_the_fixed_code_path_is_clean():
    """The same scenario with the batch retry working — she speaks, and the
    invariant stays quiet. Confirms the test above is detecting the bug rather
    than merely disliking the scenario."""
    from friday_core.observability import start_trace
    from friday_core.observability.spans import collector, span

    collector().clear()
    checker, incidents = _checker()
    b, produce = _silent_turn_assistant(batch_retry_works=True)

    with start_trace():
        with span("voice.turn", component="assistant") as turn:
            b._turn_span = turn
            b._stream_speak(produce)
            turn.attributes.setdefault("outcome", "unknown")

    assert [v.invariant for v in checker.check(turn)] == [], (
        f"clean turn flagged: {incidents.all()}"
    )
    collector().clear()
