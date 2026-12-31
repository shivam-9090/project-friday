"""P1.5.1 — walk away from the desk and carry on from your phone.

Acceptance criterion from plan.exucation.md:

    begin on desktop, walk away, continue on phone with "continue" — zero
    context loss.

`first.talk.md` §16 draws a distinction this codebase has always conflated:
the VOICE SESSION (a microphone, a speaker, a WebRTC connection — a property
of a device) versus the CONVERSATION (what is being talked about — not a
property of any device). Picking up your phone changes the first and must not
touch the second.

Getting it wrong in the obvious way produces the failure §15 names: desktop
FRIDAY, phone FRIDAY and LiveKit FRIDAY quietly become three slightly
different people, each with their own idea of what you just said.

The criterion says ZERO context loss, so most of what follows is about the
transcript travelling — a shared conversation_id that resolves to an empty
session is a handoff in name only, and "continue" would be answered with
"continue what?".
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from friday_core.realtime.handoff import (  # noqa: E402
    Handoff, carried_context_is_intact, hand_off, is_continuation,
    is_superseded, resume_context, resume_prompt)
from friday_core.realtime.session import ConversationSession  # noqa: E402
from friday_core.realtime.store import (  # noqa: E402
    SessionStore, from_payload, to_payload)


def _desktop_conversation() -> ConversationSession:
    session = ConversationSession(device_id="desktop", voice_session_id="vs_desk")
    session.record("user", "what were we doing with the mobile app")
    session.record("assistant", "the continuous microphone architecture")
    session.record("user", "right, and the barge-in part")
    session.record("assistant", "that stops playback within 250 milliseconds")
    return session


# ── the acceptance scenario, end to end ─────────────────────────────────────

def test_begin_on_desktop_continue_on_phone_with_zero_context_loss():
    store = SessionStore(client=None)
    desk = store.get_or_create(device_id="desktop")
    desk.record("user", "run the tests and tell me about the mobile work")
    desk.record("assistant", "the continuous microphone architecture")
    desk.running_tools["run_tests"] = {"state": "running"}
    before = from_payload(to_payload(desk))

    # walk away; the phone connects to the SAME conversation
    phone = store.get_or_create(conversation_id=desk.conversation_id,
                                device_id="phone")
    handoff = hand_off(phone, device_id="phone")

    assert handoff.conversation_id == desk.conversation_id
    assert carried_context_is_intact(before, phone)

    # "Continue."
    assert is_continuation("continue") is True
    prompt = resume_prompt(phone)
    assert "continuous microphone architecture" in prompt
    assert "run_tests" in prompt


def test_the_conversation_id_survives_the_handoff():
    """The whole point. The audio session changes; the conversation does
    not."""
    session = _desktop_conversation()
    original = session.conversation_id

    hand_off(session, device_id="phone")

    assert session.conversation_id == original


def test_the_voice_session_does_change():
    session = _desktop_conversation()

    handoff = hand_off(session, device_id="phone")

    assert handoff.voice_session_id != "vs_desk"
    assert session.voice_session_id == handoff.voice_session_id


def test_the_transcript_travels():
    """A shared conversation_id that resolves to an empty session is a handoff
    in name only."""
    session = _desktop_conversation()

    handoff = hand_off(session, device_id="phone")

    assert handoff.turns_carried == 4
    assert session.transcript[-1]["text"].startswith("that stops playback")


def test_detached_work_travels_too():
    """The job you walked away FROM is the likeliest subject of "continue"."""
    session = _desktop_conversation()
    session.running_tools["run_tests"] = {"state": "running"}

    handoff = hand_off(session, device_id="phone")

    assert handoff.tools_still_running == 1
    assert "run_tests" in resume_context(session)


def test_the_handoff_survives_the_store_round_trip():
    """The two devices are two processes. Anything that does not serialise
    does not travel."""
    session = _desktop_conversation()
    session.running_tools["run_tests"] = {"state": "running"}

    restored = from_payload(to_payload(session))

    assert carried_context_is_intact(session, restored)


# ── the previous device must stop ───────────────────────────────────────────

def test_the_previous_voice_session_is_retired():
    """Two devices both believing they are live means two microphones, two
    speakers, and her own voice arriving from a room she is not in."""
    session = _desktop_conversation()

    hand_off(session, device_id="phone")

    assert "vs_desk" in session.previous_sessions


def test_a_superseded_device_can_tell():
    """Otherwise it keeps a microphone open on a conversation someone else is
    having."""
    session = _desktop_conversation()
    hand_off(session, device_id="phone")

    assert is_superseded(session, "vs_desk") is True
    assert is_superseded(session, session.voice_session_id) is False


def test_an_unknown_voice_session_is_not_reported_as_superseded():
    """Claiming it was would tell a device that never held the conversation to
    stop listening."""
    session = _desktop_conversation()
    hand_off(session, device_id="phone")

    assert is_superseded(session, "vs_never_seen") is False


def test_an_empty_voice_session_is_not_superseded():
    assert is_superseded(_desktop_conversation(), "") is False


def test_handing_back_retires_the_phone_in_turn():
    session = _desktop_conversation()
    hand_off(session, device_id="phone")
    phone_session = session.voice_session_id

    hand_off(session, device_id="desktop")

    assert is_superseded(session, phone_session) is True
    assert session.device_id == "desktop"


def test_reconnecting_the_same_voice_session_does_not_retire_it():
    """A dropped WebSocket that comes back is not a handoff."""
    session = _desktop_conversation()

    hand_off(session, device_id="desktop", voice_session_id="vs_desk")

    assert session.previous_sessions == []
    assert is_superseded(session, "vs_desk") is False


def test_a_first_connection_is_not_a_takeover():
    session = ConversationSession(device_id=None)

    handoff = hand_off(session, device_id="desktop")

    assert handoff.took_over is False


# ── recognising "continue" ──────────────────────────────────────────────────

@pytest.mark.parametrize("text", [
    "continue", "carry on", "keep going", "where were we", "resume",
    "what were we talking about", "Continue.", "  CARRY ON  ",
])
def test_asking_to_resume(text):
    assert is_continuation(text) is True


@pytest.mark.parametrize("text", [
    "continue the deployment", "carry on with the docker restart",
    "keep going until it finishes", "resume the download", "",
    "what were we talking about yesterday with redis",
])
def test_a_command_that_merely_contains_continue_is_not_a_resume(text):
    """A substring match would fire on "continue the deployment", which is a
    command, not a request to pick up a thread."""
    assert is_continuation(text) is False


# ── what she is told ────────────────────────────────────────────────────────

def test_the_resume_context_is_the_actual_exchange():
    """Deliberately not a summary: a summary of six lines is longer than the
    six lines, and loses what was literally last said — which is the thing
    that makes resumption work."""
    context = resume_context(_desktop_conversation())

    assert "you: right, and the barge-in part" in context
    assert "friday: that stops playback within 250 milliseconds" in context


def test_the_context_is_bounded():
    session = ConversationSession()
    for i in range(40):
        session.record("user", f"line {i}")

    assert len(session.transcript) <= ConversationSession.MAX_TRANSCRIPT_TURNS
    assert len(resume_context(session, turns=6).splitlines()) <= 6


def test_the_oldest_lines_are_the_ones_dropped():
    session = ConversationSession()
    for i in range(40):
        session.record("user", f"line {i}")

    assert session.transcript[-1]["text"] == "line 39"
    assert all(e["text"] != "line 0" for e in session.transcript)


def test_a_summary_is_included_when_there_is_one():
    session = _desktop_conversation()
    session.context_summary = "working through phase 1 of the voice plan"

    assert "phase 1 of the voice plan" in resume_context(session)


def test_she_is_told_not_to_greet_him_again():
    """He did not arrive. He walked across the room."""
    prompt = resume_prompt(_desktop_conversation())

    assert "do not greet him again" in prompt
    assert "do not" in prompt and "summarise it back" in prompt


def test_nothing_to_resume_says_so_rather_than_inventing_a_thread():
    """Better to answer "continue what?" honestly."""
    assert resume_prompt(ConversationSession()) is None


def test_blank_transcript_entries_are_ignored():
    session = ConversationSession()
    session.record("user", "   ")
    session.record("assistant", "")

    assert session.transcript == []


# ── the integrity check itself ──────────────────────────────────────────────

def test_the_integrity_check_notices_a_lost_transcript():
    """"Zero context loss" is the acceptance criterion, and a criterion nobody
    can evaluate is a wish."""
    before = _desktop_conversation()
    after = from_payload(to_payload(before))
    after.transcript = []

    assert carried_context_is_intact(before, after) is False


def test_the_integrity_check_notices_a_lost_conversation():
    before = _desktop_conversation()
    after = from_payload(to_payload(before))
    after.conversation_id = "conv_something_else"

    assert carried_context_is_intact(before, after) is False


def test_the_integrity_check_notices_dropped_missions():
    before = _desktop_conversation()
    before.running_tools["run_tests"] = {"state": "running"}
    after = from_payload(to_payload(before))
    after.running_tools = {}

    assert carried_context_is_intact(before, after) is False


def test_the_integrity_check_ignores_what_is_meant_to_change():
    """The device and the voice session are supposed to be different — that is
    what a handoff IS."""
    before = _desktop_conversation()
    after = from_payload(to_payload(before))
    hand_off(after, device_id="phone")

    assert carried_context_is_intact(before, after) is True


# ── the live tracks are still not carried ───────────────────────────────────

def test_a_handed_off_session_does_not_claim_the_old_device_is_speaking():
    """P1.1.2's rule, which a handoff must not quietly undo: live tracks are
    not serialised, because a restored session claiming OUTPUT=speaking
    describes a speaker in another room."""
    from friday_core.realtime.session import OutputState, Track

    before = _desktop_conversation()
    before.transition(Track.OUTPUT, OutputState.SYNTHESIZING)

    after = from_payload(to_payload(before))

    assert after.output is OutputState.SILENT


# ── the runtime is where a device actually attaches ─────────────────────────

def _runtime():
    from unittest.mock import MagicMock

    from friday_core.realtime.runtime import ConversationRuntime

    orchestrator = MagicMock()
    orchestrator.process_turn.return_value = MagicMock(
        speech_text="the continuous microphone architecture", display_text="")
    return ConversationRuntime(orchestrator, sessions=SessionStore(client=None))


def test_attaching_a_device_keeps_the_conversation():
    runtime = _runtime()
    session, _ = runtime.attach(device_id="desktop")

    same, handoff = runtime.attach(device_id="phone",
                                   conversation_id=session.conversation_id)

    assert same.conversation_id == session.conversation_id
    assert handoff.took_over is True
    assert handoff.to_device == "phone"


def test_a_turn_through_the_runtime_lands_in_the_travelling_transcript():
    """Without this the conversation id travels and nothing else does."""
    runtime = _runtime()
    session, _ = runtime.attach(device_id="desktop")

    runtime.process_turn("what were we doing with the mobile app",
                         session=session)

    assert [e["role"] for e in session.transcript] == ["user", "assistant"]
    assert "continuous microphone" in session.transcript[-1]["text"]


def test_the_phone_reads_what_the_desktop_said():
    """The acceptance scenario, through the runtime rather than by hand."""
    runtime = _runtime()
    desk, _ = runtime.attach(device_id="desktop")
    runtime.process_turn("what were we doing with the mobile app", session=desk)

    phone, _ = runtime.attach(device_id="phone",
                              conversation_id=desk.conversation_id)

    note = runtime.resume_note(phone)
    assert note is not None
    assert "continuous microphone architecture" in note


def test_a_fresh_conversation_has_nothing_to_resume():
    runtime = _runtime()
    session, _ = runtime.attach(device_id="desktop")

    assert runtime.resume_note(session) is None


def test_a_reply_with_only_display_text_still_travels():
    """A turn that produced no speech is still part of the conversation."""
    from unittest.mock import MagicMock

    runtime = _runtime()
    runtime._orchestrator.process_turn.return_value = MagicMock(
        speech_text="", display_text="here is the table")
    session, _ = runtime.attach(device_id="desktop")

    runtime.process_turn("show me the table", session=session)

    assert session.transcript[-1]["text"] == "here is the table"
