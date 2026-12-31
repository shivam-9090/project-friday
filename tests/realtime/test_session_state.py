"""P1.1.1 — four parallel state tracks.

Acceptance criterion from plan.exucation.md:

    the state INPUT=listening, BRAIN=generating, OUTPUT=speaking,
    TOOLS=running is representable and reachable in a test. Illegal
    combinations are rejected explicitly.

That single assertion is the whole point of Phase 1. In the current loop it
is not merely unreached, it is unrepresentable — one variable cannot be in
four places, so "speaking" necessarily means "not listening" and no amount of
making each stage faster produces a conversation.
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT))

from friday_core.realtime import (  # noqa: E402
    BrainState,
    ConversationSession,
    InputState,
    InvalidTransition,
    OutputState,
    ToolState,
    Track,
)
from friday_core.realtime.session import InvariantViolation  # noqa: E402


def _session() -> ConversationSession:
    return ConversationSession(device_id="office-pc")


# ── THE acceptance test ─────────────────────────────────────────────────────

def test_all_four_tracks_can_be_active_at_once():
    """Hearing you, thinking about what you said before, speaking the answer
    to the thing before that, and waiting on a tool from earlier."""
    s = _session()

    s.transition(Track.INPUT, InputState.SPEECH)
    s.transition(Track.BRAIN, BrainState.GENERATING)
    s.transition(Track.OUTPUT, OutputState.SYNTHESIZING)
    s.transition(Track.OUTPUT, OutputState.SPEAKING)
    s.transition(Track.TOOLS, ToolState.RUNNING)

    assert s.snapshot() == {
        "input": "speech",
        "brain": "generating",
        "output": "speaking",
        "tools": "running",
    }


def test_listening_is_never_blocked_by_being_busy():
    """The old loop's central mistake: `is_busy` was the reason not to listen."""
    s = _session()
    s.transition(Track.BRAIN, BrainState.GENERATING)
    s.transition(Track.OUTPUT, OutputState.SYNTHESIZING)

    assert s.is_busy is True
    assert s.can_accept_speech is True

    s.transition(Track.INPUT, InputState.SPEECH)   # must be permitted
    assert s.input is InputState.SPEECH


def test_tracks_move_independently():
    s = _session()
    s.transition(Track.BRAIN, BrainState.GENERATING)

    assert s.input is InputState.SILENCE
    assert s.output is OutputState.SILENT
    assert s.tools is ToolState.IDLE


# ── the pause that is not an ending ─────────────────────────────────────────

def test_a_thinking_pause_can_return_to_speech():
    """"I think first we should change the..." [2s] "...mobile architecture."

    Simple VAD calls that an ending and answers over the top of you. The
    possible_end state exists so a pause can be reconsidered."""
    s = _session()
    s.transition(Track.INPUT, InputState.SPEECH)
    s.transition(Track.INPUT, InputState.POSSIBLE_END)
    s.transition(Track.INPUT, InputState.SPEECH)      # they kept talking

    assert s.input is InputState.SPEECH


def test_a_confirmed_ending_commits():
    s = _session()
    s.transition(Track.INPUT, InputState.SPEECH)
    s.transition(Track.INPUT, InputState.POSSIBLE_END)
    s.transition(Track.INPUT, InputState.COMMITTED)

    assert s.input is InputState.COMMITTED


def test_input_cannot_commit_without_passing_through_possible_end():
    """Committing straight from speech is the endpoint decision skipped."""
    s = _session()
    s.transition(Track.INPUT, InputState.SPEECH)

    with pytest.raises(InvalidTransition):
        s.transition(Track.INPUT, InputState.COMMITTED)


def test_a_fast_follow_up_can_start_immediately_after_committing():
    s = _session()
    s.transition(Track.INPUT, InputState.SPEECH)
    s.transition(Track.INPUT, InputState.POSSIBLE_END)
    s.transition(Track.INPUT, InputState.COMMITTED)

    s.transition(Track.INPUT, InputState.SPEECH)      # they carried straight on
    assert s.input is InputState.SPEECH


# ── illegal transitions are rejected loudly ─────────────────────────────────

def test_speech_cannot_appear_from_nowhere_mid_output():
    s = _session()

    with pytest.raises(InvalidTransition):
        s.transition(Track.OUTPUT, OutputState.SPEAKING)   # never synthesised


def test_a_tool_cannot_complete_without_running():
    s = _session()

    with pytest.raises(InvalidTransition):
        s.transition(Track.TOOLS, ToolState.COMPLETED)


def test_the_error_says_what_was_allowed():
    """A rejection that does not say what WAS possible just moves the puzzle."""
    s = _session()

    with pytest.raises(InvalidTransition, match="allowed"):
        s.transition(Track.TOOLS, ToolState.COMPLETED)


def test_a_state_from_the_wrong_track_is_rejected():
    s = _session()

    with pytest.raises(InvalidTransition, match="takes"):
        s.transition(Track.BRAIN, OutputState.SPEAKING)


def test_transitioning_to_the_current_state_is_a_no_op():
    s = _session()
    s.transition(Track.INPUT, InputState.SILENCE)      # already there

    assert s.history() == []


# ── cross-track invariants ──────────────────────────────────────────────────

def test_output_cannot_be_interrupted_while_input_is_silent():
    """A barge-in with nobody speaking. This is the false-trigger that made
    her cut herself off on room noise — now unrepresentable, not just rare."""
    s = _session()
    s.transition(Track.OUTPUT, OutputState.SYNTHESIZING)
    s.transition(Track.OUTPUT, OutputState.SPEAKING)

    with pytest.raises(InvariantViolation, match="nothing interrupted her"):
        s.transition(Track.OUTPUT, OutputState.INTERRUPTED)


def test_a_real_barge_in_is_allowed():
    s = _session()
    s.transition(Track.OUTPUT, OutputState.SYNTHESIZING)
    s.transition(Track.OUTPUT, OutputState.SPEAKING)
    s.transition(Track.INPUT, InputState.SPEECH)          # the user speaks

    s.transition(Track.OUTPUT, OutputState.INTERRUPTED)   # now legitimate
    assert s.output is OutputState.INTERRUPTED


def test_the_brain_cannot_be_cancelled_when_it_was_not_running():
    """Enforced by the transition table, not a cross-track invariant —
    CANCELLED is only reachable from GENERATING and WAITING_TOOL, so a
    separate guard could never fire."""
    s = _session()

    with pytest.raises(InvalidTransition):
        s.transition(Track.BRAIN, BrainState.CANCELLED)


def test_generation_can_be_cancelled_mid_tool_wait():
    """Barge-in during a tool round has to cancel the whole turn, not wait."""
    s = _session()
    s.transition(Track.BRAIN, BrainState.GENERATING)
    s.transition(Track.BRAIN, BrainState.WAITING_TOOL)

    s.transition(Track.BRAIN, BrainState.CANCELLED)
    assert s.brain is BrainState.CANCELLED


def test_a_failed_invariant_leaves_the_state_untouched():
    """A rejected transition must not half-apply."""
    s = _session()
    s.transition(Track.OUTPUT, OutputState.SYNTHESIZING)
    s.transition(Track.OUTPUT, OutputState.SPEAKING)

    with pytest.raises(InvariantViolation):
        s.transition(Track.OUTPUT, OutputState.INTERRUPTED)

    assert s.output is OutputState.SPEAKING
    assert not any(h[3] == "interrupted" for h in s.history())


# ── streaming speech ────────────────────────────────────────────────────────

def test_output_alternates_between_synthesising_and_speaking():
    """Phrase N+1 is synthesised while phrase N plays — the gapless case."""
    s = _session()
    s.transition(Track.OUTPUT, OutputState.SYNTHESIZING)
    s.transition(Track.OUTPUT, OutputState.SPEAKING)
    s.transition(Track.OUTPUT, OutputState.SYNTHESIZING)
    s.transition(Track.OUTPUT, OutputState.SPEAKING)

    assert s.output is OutputState.SPEAKING


def test_is_speaking_covers_both_halves_of_producing_audio():
    s = _session()
    s.transition(Track.OUTPUT, OutputState.SYNTHESIZING)
    assert s.is_speaking is True
    s.transition(Track.OUTPUT, OutputState.SPEAKING)
    assert s.is_speaking is True


# ── the session outlives the turn ───────────────────────────────────────────

def test_the_conversation_survives_a_turn_ending():
    """A new brain per turn is how desktop, phone and LiveKit FRIDAY quietly
    become three slightly different people."""
    s = _session()
    conversation = s.conversation_id
    s.transition(Track.BRAIN, BrainState.GENERATING)
    s.transition(Track.OUTPUT, OutputState.SYNTHESIZING)

    s.reset_turn()

    assert s.conversation_id == conversation
    assert s.brain is BrainState.IDLE
    assert s.output is OutputState.SILENT


def test_resetting_a_turn_does_not_clobber_speech_already_arriving():
    """The user may already be saying the next thing; discarding that is how
    a fast follow-up gets eaten."""
    s = _session()
    s.transition(Track.INPUT, InputState.SPEECH)

    s.reset_turn()

    assert s.input is InputState.SPEECH


def test_a_detached_tool_keeps_running_across_a_turn_boundary():
    """Mission tools outlive the conversation turn that started them."""
    s = _session()
    s.transition(Track.TOOLS, ToolState.RUNNING)
    s.running_tools["job_1"] = {"name": "run_tests"}

    s.reset_turn()

    assert s.tools is ToolState.RUNNING
    assert "job_1" in s.running_tools


# ── observability and threading ─────────────────────────────────────────────

def test_transitions_are_observable():
    seen = []
    s = _session()
    s.subscribe(lambda track, old, new: seen.append((track, old.value, new.value)))

    s.transition(Track.BRAIN, BrainState.GENERATING)

    assert seen == [(Track.BRAIN, "idle", "generating")]


def test_a_broken_listener_cannot_break_a_turn():
    s = _session()
    s.subscribe(lambda *a: (_ for _ in ()).throw(RuntimeError("bad listener")))

    s.transition(Track.BRAIN, BrainState.GENERATING)   # must not raise
    assert s.brain is BrainState.GENERATING


def test_history_records_what_happened():
    s = _session()
    s.transition(Track.INPUT, InputState.SPEECH)
    s.transition(Track.BRAIN, BrainState.GENERATING)

    moves = [(h[1], h[2], h[3]) for h in s.history()]
    assert moves == [(Track.INPUT, "silence", "speech"),
                     (Track.BRAIN, "idle", "generating")]


def test_concurrent_track_updates_do_not_corrupt_the_session():
    """The voice path is threaded — the barge monitor, both TTS workers and
    the background learner all touch this."""
    s = _session()
    start = threading.Barrier(4)
    errors: list[Exception] = []

    def move(track, states):
        try:
            start.wait()
            for state in states:
                try:
                    s.transition(track, state)
                except (InvalidTransition, InvariantViolation):
                    pass          # racing legitimately; not corruption
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [
        threading.Thread(target=move, args=(Track.INPUT, list(InputState) * 5)),
        threading.Thread(target=move, args=(Track.BRAIN, list(BrainState) * 5)),
        threading.Thread(target=move, args=(Track.OUTPUT, list(OutputState) * 5)),
        threading.Thread(target=move, args=(Track.TOOLS, list(ToolState) * 5)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    snapshot = s.snapshot()
    assert set(snapshot) == {"input", "brain", "output", "tools"}
    # Every track still holds a value legal for its own type.
    assert snapshot["input"] in {s.value for s in InputState}
    assert snapshot["brain"] in {s.value for s in BrainState}
    assert snapshot["output"] in {s.value for s in OutputState}
    assert snapshot["tools"] in {s.value for s in ToolState}


def test_every_track_state_is_reachable_from_rest():
    """A state nothing can reach is a state that should not exist."""
    from friday_core.realtime.session import _TRANSITIONS

    for track, table in _TRANSITIONS.items():
        reachable = {s for targets in table.values() for s in targets}
        declared = set(table)
        unreachable = declared - reachable - {next(iter(declared))}
        assert not unreachable, f"{track.value} has unreachable states: {unreachable}"
