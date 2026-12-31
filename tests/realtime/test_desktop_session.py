"""P1.5.1, live — the desktop is a device holding a conversation.

The handoff machinery shipped first and the desktop voice loop did not use it.
It called `process_turn` with no session, so nothing it said ever reached the
travelling transcript: a phone attaching to the same conversation_id got an id
and an empty exchange, and "continue" would be answered with "continue what?"
— the exact failure the acceptance criterion exists to catch.

The distinction being made live here is §16's: this PROCESS is a device, not a
conversation. The microphone, the speaker and the LiveKit connection belong to
the desktop. What is being talked about does not belong to it at all.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from friday.assistant import Baymax  # noqa: E402
from friday_core.realtime.runtime import ConversationRuntime  # noqa: E402
from friday_core.realtime.store import SessionStore  # noqa: E402

ASSISTANT_SRC = (ROOT / "backend" / "friday" / "assistant.py").read_text()


def _runtime(reply="the continuous microphone architecture"):
    orchestrator = MagicMock()
    orchestrator.process_turn.return_value = MagicMock(
        speech_text=reply, display_text="")
    return ConversationRuntime(orchestrator, sessions=SessionStore(client=None))


# ── the desktop attaches ────────────────────────────────────────────────────

def test_the_desktop_attaches_as_a_device():
    assert "self.orchestrator.attach(" in ASSISTANT_SRC
    assert 'device_id=str(getattr(self.cfg, "device_id", "desktop"))' in ASSISTANT_SRC


def test_attaching_never_blocks_startup():
    section = ASSISTANT_SRC[ASSISTANT_SRC.index("self.session = None"):]
    section = section[:600]

    assert "except Exception" in section


def test_both_generation_paths_carry_the_session():
    """The streaming path and the batch fallback are two code paths to the
    same turn, and a session that only travels on one of them is a transcript
    with holes in it."""
    assert ASSISTANT_SRC.count('session=getattr(self, "session", None)') == 2


# ── turns reach the travelling transcript ───────────────────────────────────

def test_a_desktop_turn_lands_in_the_conversation():
    runtime = _runtime()
    session, _ = runtime.attach(device_id="desktop")

    runtime.process_turn("what were we doing with the mobile app",
                         session=session)

    assert [e["role"] for e in session.transcript] == ["user", "assistant"]


def test_the_phone_can_then_pick_it_up():
    """The acceptance scenario, with the desktop turn produced the way the
    voice loop produces it."""
    from friday_core.realtime.handoff import is_continuation

    runtime = _runtime()
    desk, _ = runtime.attach(device_id="desktop")
    runtime.process_turn("what were we doing with the mobile app", session=desk)

    phone, handoff = runtime.attach(device_id="phone",
                                    conversation_id=desk.conversation_id)

    assert handoff.turns_carried == 2
    assert is_continuation("continue")
    assert "continuous microphone architecture" in runtime.resume_note(phone)


# ── "continue" ──────────────────────────────────────────────────────────────

def _stub_with(session):
    stub = object.__new__(Baymax)
    stub.session = session
    return stub


def test_continue_gets_the_conversation_appended_to_the_note():
    runtime = _runtime()
    session, _ = runtime.attach(device_id="desktop")
    runtime.process_turn("what were we doing", session=session)

    note = _stub_with(session)._with_resume_note("continue", "be brief")

    assert "be brief" in note
    assert "continuous microphone architecture" in note


def test_an_ordinary_command_gets_no_resume_note():
    runtime = _runtime()
    session, _ = runtime.attach(device_id="desktop")
    runtime.process_turn("what were we doing", session=session)

    note = _stub_with(session)._with_resume_note("open spotify", "be brief")

    assert note == "be brief"


def test_a_command_that_merely_starts_with_continue_is_not_a_resume():
    """"continue the deployment" is an instruction, not a request to pick up a
    thread."""
    runtime = _runtime()
    session, _ = runtime.attach(device_id="desktop")
    runtime.process_turn("what were we doing", session=session)

    note = _stub_with(session)._with_resume_note("continue the deployment", "x")

    assert note == "x"


def test_continue_with_nothing_to_resume_says_nothing_extra():
    """Better she answers "continue what?" honestly than invents a thread."""
    runtime = _runtime()
    session, _ = runtime.attach(device_id="desktop")

    assert _stub_with(session)._with_resume_note("continue", "be brief") == "be brief"


def test_a_process_with_no_session_is_unaffected():
    assert _stub_with(None)._with_resume_note("continue", "be brief") == "be brief"


def test_a_stub_assistant_tolerates_it():
    stub = object.__new__(Baymax)

    assert stub._with_resume_note("continue", "be brief") == "be brief"


def test_a_broken_session_does_not_break_the_turn():
    """Resumption is a convenience. It gets no vote on whether she answers."""
    broken = MagicMock()
    broken.transcript = property(lambda self: (_ for _ in ()).throw(RuntimeError))

    assert _stub_with(broken)._with_resume_note("continue", "be brief") is not None


def test_the_note_is_only_added_where_the_turn_is_generated():
    """Adding it earlier would put it on turns that never reach the model."""
    assert ASSISTANT_SRC.index("note = self._voice_note(\"pc\")") < \
        ASSISTANT_SRC.index("self._with_resume_note(command, note)")
