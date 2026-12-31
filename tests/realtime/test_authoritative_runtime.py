"""P1.1.3 / DECISION-4 — one runtime, many transports.

Acceptance criterion from plan.exucation.md:

    an architecture note plus interface definitions; implementation lands
    across P1.4/P1.7.

The failure being removed, from first.talk.md §15:

    Desktop Friday / Phone Friday / LiveKit Friday quietly become three
    slightly different people.

Three orchestrators means three memories, three personas, three sets of tool
state and three conversation histories. This project has already met that
shape in miniature three times — two STT engines where the weaker one was
live, two launcher implementations where the unverified one ran, two copies
of "is the model on the GPU?". Every time, the duplicate that mattered was
the one nobody was looking at.
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT))

from friday_core.realtime.runtime import (  # noqa: E402
    ConversationRuntime, MediaAdapter, install, reset, runtime)
from friday_core.realtime.store import SessionStore  # noqa: E402


@pytest.fixture(autouse=True)
def _clean():
    reset()
    yield
    reset()


def _orchestrator():
    orch = MagicMock()
    orch.process_turn.return_value = MagicMock(
        display_text="done", speech_text="done")
    return orch


# ── one runtime ─────────────────────────────────────────────────────────────

def test_installing_twice_returns_the_same_runtime():
    """Two components racing to install must not produce two brains — that is
    the exact bug this module exists to remove."""
    first = install(_orchestrator())
    second = install(_orchestrator())

    assert first is second


def test_the_second_installer_does_not_replace_the_first():
    original = _orchestrator()
    install(original)
    install(_orchestrator())

    runtime().process_turn("hello")

    assert original.process_turn.called


def test_concurrent_installs_produce_exactly_one_runtime():
    seen = []
    start = threading.Barrier(8)

    def race():
        start.wait()
        seen.append(install(_orchestrator()))

    threads = [threading.Thread(target=race) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len({id(r) for r in seen}) == 1


def test_there_is_no_runtime_until_one_is_installed():
    assert runtime() is None


# ── the transport boundary ──────────────────────────────────────────────────

def test_the_media_adapter_protocol_has_no_way_to_think():
    """The boundary stated as an interface: a transport that reaches for a
    brain has stopped being a transport."""
    methods = {m for m in dir(MediaAdapter) if not m.startswith("_")}

    assert "deliver_text" in methods
    assert "deliver_speech" in methods
    for forbidden in ("think", "decide", "orchestrator", "process_turn", "brain"):
        assert forbidden not in methods


def test_a_transport_can_register_and_be_found():
    class _Adapter:
        name = "livekit"

        def deliver_text(self, session, text): ...
        def deliver_speech(self, session, text): ...

    rt = install(_orchestrator())
    rt.register_adapter(_Adapter())

    assert rt.adapter("livekit") is not None
    assert rt.adapter("nope") is None


def test_a_conforming_adapter_satisfies_the_protocol():
    class _Adapter:
        name = "websocket"

        def deliver_text(self, session, text): ...
        def deliver_speech(self, session, text): ...

    assert isinstance(_Adapter(), MediaAdapter)


# ── turns go through the one brain ──────────────────────────────────────────

def test_a_turn_is_executed_by_the_shared_orchestrator():
    orch = _orchestrator()
    rt = ConversationRuntime(orch, sessions=SessionStore(client=None))

    rt.process_turn("what time is it", source="pc")

    orch.process_turn.assert_called_once()
    assert orch.process_turn.call_args.args[0] == "what time is it"


def test_a_turn_is_recorded_on_its_session():
    orch = _orchestrator()
    sessions = SessionStore(client=None)
    rt = ConversationRuntime(orch, sessions=sessions)
    session = rt.session_for(device_id="office-pc")

    rt.process_turn("hello", session=session)

    assert session.committed_turn["text"] == "hello"
    assert session.committed_turn["display_text"] == "done"


def test_the_session_id_is_passed_to_the_brain():
    """So the orchestrator's own history lines up with the runtime's."""
    orch = _orchestrator()
    rt = ConversationRuntime(orch, sessions=SessionStore(client=None))
    session = rt.session_for(device_id="office-pc")

    rt.process_turn("hello", session=session)

    assert orch.process_turn.call_args.kwargs["conversation_id"] == \
        session.conversation_id


def test_two_transports_share_one_conversation():
    """The handoff case, and the whole point: desktop and phone talking to
    the same FRIDAY rather than to two of them."""
    rt = ConversationRuntime(_orchestrator(), sessions=SessionStore(client=None))

    desktop = rt.session_for(device_id="office-pc")
    phone = rt.session_for(conversation_id=desktop.conversation_id,
                           device_id="moto-g54")

    assert phone.conversation_id == desktop.conversation_id


def test_unlifted_orchestrator_attributes_still_work():
    """A migration seam: call sites move to the runtime before every
    orchestrator responsibility has an explicit method here."""
    orch = _orchestrator()
    orch.persona = "the persona object"
    rt = ConversationRuntime(orch, sessions=SessionStore(client=None))

    assert rt.persona == "the persona object"


# ── the entry points actually use it ────────────────────────────────────────

@pytest.mark.parametrize("path,label", [
    ("apps/agent/main.py", "the LiveKit agent"),
    ("apps/api/main.py", "the control plane"),
    ("backend/friday/assistant.py", "the desktop voice loop"),
])
def test_no_entry_point_builds_a_brain_unconditionally(path, label):
    """Each one must check for an existing runtime first. An unconditional
    ConversationOrchestrator(...) is a second brain by construction."""
    source = (ROOT / path).read_text()

    assert "friday_core.realtime.runtime" in source, (
        f"{label} does not attach to the authoritative runtime")

    for line in source.splitlines():
        stripped = line.strip()
        if stripped.startswith("orchestrator = ConversationOrchestrator("):
            pytest.fail(f"{label} builds a brain unconditionally: {stripped}")


def test_every_entry_point_reuses_an_existing_runtime_when_there_is_one():
    for path in ("apps/agent/main.py", "apps/api/main.py",
                 "backend/friday/assistant.py"):
        source = (ROOT / path).read_text()
        assert "is None" in source, f"{path} never checks for an existing runtime"


def test_the_architecture_note_exists_and_states_the_boundary():
    note = (ROOT / "friday_core" / "realtime" / "runtime.py").read_text()

    assert "THE RUNTIME OWNS" in note
    assert "A TRANSPORT OWNS" in note
    # The quote wraps across lines in the docstring, so match the half that
    # survives the wrap rather than the whole sentence.
    assert "slightly different people" in note
