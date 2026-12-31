"""P1.1.2 — session lifecycle and persistence.

Acceptance criteria from plan.exucation.md:

    a 20-turn conversation uses exactly one session; killing and restarting
    the backend resumes the same conversation_id with context intact.

The design decision worth arguing with is what a restart restores. The
answer here is: the conversation, and NOT the live tracks. The audio buffer,
the in-flight generation and the playback stream did not survive the process,
so restoring output=speaking would assert that FRIDAY is talking when no
sound can possibly be coming out.

That is the same shape of false claim this codebase keeps paying for —
"brain resident in vram" for a model half on the CPU, a tool reporting
success it never verified, a turn marked spoken with nothing delivered. After
a restart the only honest value for "what is happening right now" is nothing.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT))

from friday_core.realtime import (  # noqa: E402
    BrainState, InputState, OutputState, ToolState, Track)
from friday_core.realtime.store import (  # noqa: E402
    SessionStore, from_payload, to_payload)


class _FakeRedis:
    """Enough Redis for setex/get/delete, and it survives a 'restart' because
    the dict outlives the SessionStore that wrote to it."""

    def __init__(self):
        self.data: dict[str, str] = {}
        self.fail = False

    def setex(self, key, ttl, value):
        if self.fail:
            raise ConnectionError("redis down")
        self.data[key] = value

    def get(self, key):
        if self.fail:
            raise ConnectionError("redis down")
        return self.data.get(key)

    def delete(self, *keys):
        if self.fail:
            raise ConnectionError("redis down")
        for key in keys:
            self.data.pop(key, None)


# ── one session per conversation, not per turn ──────────────────────────────

def test_twenty_turns_use_exactly_one_session():
    """The acceptance criterion. The old loop rebuilt its state every turn."""
    store = SessionStore(client=_FakeRedis())
    session = store.get_or_create(device_id="office-pc")

    ids = set()
    for _ in range(20):
        s = store.get_or_create(device_id="office-pc")
        ids.add(s.conversation_id)
        # a whole turn happens
        s.transition(Track.INPUT, InputState.SPEECH)
        s.transition(Track.INPUT, InputState.POSSIBLE_END)
        s.transition(Track.INPUT, InputState.COMMITTED)
        s.transition(Track.BRAIN, BrainState.GENERATING)
        s.transition(Track.OUTPUT, OutputState.SYNTHESIZING)
        s.transition(Track.OUTPUT, OutputState.SPEAKING)
        s.reset_turn()
        s.transition(Track.INPUT, InputState.SILENCE)

    assert ids == {session.conversation_id}
    assert len(store.active()) == 1


def test_a_device_resumes_its_own_conversation():
    store = SessionStore(client=_FakeRedis())
    first = store.get_or_create(device_id="moto-g54")

    assert store.get_or_create(device_id="moto-g54").conversation_id == \
        first.conversation_id


def test_different_devices_get_different_conversations_by_default():
    store = SessionStore(client=_FakeRedis())

    a = store.get_or_create(device_id="office-pc")
    b = store.get_or_create(device_id="moto-g54")

    assert a.conversation_id != b.conversation_id


def test_an_explicit_conversation_id_wins_over_the_device_default():
    """The handoff case: the phone joins the conversation the desktop started."""
    store = SessionStore(client=_FakeRedis())
    desktop = store.get_or_create(device_id="office-pc")

    phone = store.get_or_create(conversation_id=desktop.conversation_id,
                                device_id="moto-g54")

    assert phone.conversation_id == desktop.conversation_id


# ── surviving a restart ─────────────────────────────────────────────────────

def test_a_restart_resumes_the_same_conversation_with_context():
    """"killing and restarting the backend resumes the same conversation_id
    with context intact"."""
    redis = _FakeRedis()

    before = SessionStore(client=redis)
    session = before.get_or_create(device_id="office-pc")
    session.context_summary = "we were debugging the mobile voice pipeline"
    session.committed_turn = {"text": "check the android service"}
    before.save(session)

    # the process dies; Redis does not
    after = SessionStore(client=redis)
    resumed = after.get_or_create(device_id="office-pc")

    assert resumed.conversation_id == session.conversation_id
    assert resumed.context_summary == "we were debugging the mobile voice pipeline"
    assert resumed.committed_turn == {"text": "check the android service"}


def test_a_restart_restores_the_tracks_to_rest():
    """THE design decision. The audio, the generation and the playback did not
    survive the process — claiming output=speaking would assert FRIDAY is
    talking when no sound can be coming out."""
    redis = _FakeRedis()

    before = SessionStore(client=redis)
    session = before.get_or_create(device_id="office-pc")
    session.transition(Track.INPUT, InputState.SPEECH)
    session.transition(Track.BRAIN, BrainState.GENERATING)
    session.transition(Track.OUTPUT, OutputState.SYNTHESIZING)
    session.transition(Track.OUTPUT, OutputState.SPEAKING)
    before.save(session)

    resumed = SessionStore(client=redis).get_or_create(device_id="office-pc")

    assert resumed.snapshot() == {
        "input": "silence", "brain": "idle",
        "output": "silent", "tools": "idle",
    }


def test_live_tracks_are_not_even_serialised():
    """So there is nothing to accidentally restore later."""
    from friday_core.realtime.session import ConversationSession

    session = ConversationSession()
    session.transition(Track.BRAIN, BrainState.GENERATING)

    payload = to_payload(session)

    assert "input" not in payload
    assert "brain" not in payload
    assert "output" not in payload
    assert "tools" not in payload


def test_detached_tools_survive_a_restart():
    """A mission running elsewhere is still running; forgetting its handle
    would orphan real work."""
    redis = _FakeRedis()
    before = SessionStore(client=redis)
    session = before.get_or_create(device_id="office-pc")
    session.running_tools["job_7"] = {"name": "run_tests", "started": 123.0}
    before.save(session)

    resumed = SessionStore(client=redis).get_or_create(device_id="office-pc")

    assert resumed.running_tools["job_7"]["name"] == "run_tests"


def test_the_conversation_start_time_is_preserved():
    redis = _FakeRedis()
    before = SessionStore(client=redis)
    session = before.get_or_create(device_id="office-pc")
    created = session.created_at
    before.save(session)

    resumed = SessionStore(client=redis).get_or_create(device_id="office-pc")

    assert resumed.created_at == pytest.approx(created, abs=0.001)


# ── serialisation edges ─────────────────────────────────────────────────────

@pytest.mark.parametrize("payload", [
    None, {}, {"conversation_id": ""}, "not a dict", [],
])
def test_an_unusable_payload_yields_nothing_rather_than_a_new_conversation(payload):
    """Inventing a conversation id here would silently split one conversation
    into two, which is worse than admitting the resume failed."""
    assert from_payload(payload) is None


def test_a_corrupt_stored_session_does_not_break_resumption():
    redis = _FakeRedis()
    redis.data["friday:realtime:session:conv_x"] = "not json"

    store = SessionStore(client=redis)
    session = store.get_or_create(conversation_id="conv_x")

    assert session.conversation_id == "conv_x"      # a fresh one, not a crash


def test_a_round_trip_preserves_the_durable_half():
    from friday_core.realtime.session import ConversationSession

    original = ConversationSession(device_id="moto-g54",
                                   voice_session_id="vs_1",
                                   context_summary="something")
    restored = from_payload(json.loads(json.dumps(to_payload(original))))

    assert restored.conversation_id == original.conversation_id
    assert restored.device_id == "moto-g54"
    assert restored.voice_session_id == "vs_1"
    assert restored.context_summary == "something"


# ── degradation ─────────────────────────────────────────────────────────────

def test_without_redis_sessions_still_work_in_process():
    store = SessionStore(client=None)

    session = store.get_or_create(device_id="office-pc")
    again = store.get_or_create(device_id="office-pc")

    assert store.durable is False
    assert again.conversation_id == session.conversation_id


def test_a_redis_outage_never_costs_a_turn():
    redis = _FakeRedis()
    redis.fail = True
    store = SessionStore(client=redis)

    session = store.get_or_create(device_id="office-pc")   # must not raise
    store.save(session)                                    # nor this

    assert session.conversation_id
    assert store.durable is False


def test_an_outage_mid_life_degrades_rather_than_raising():
    redis = _FakeRedis()
    store = SessionStore(client=redis)
    session = store.get_or_create(device_id="office-pc")

    redis.fail = True
    store.save(session)

    assert store.durable is False
    assert store.get_or_create(device_id="office-pc").conversation_id == \
        session.conversation_id      # still served from memory


def test_tests_never_reach_the_real_session_store():
    """Test sessions leaking into the live store is a mistake this project has
    already made twice with a shared Redis."""
    from friday_core.realtime.store import _redis

    assert _redis() is None


# ── housekeeping ────────────────────────────────────────────────────────────

def test_forgetting_a_session_removes_it_everywhere():
    redis = _FakeRedis()
    store = SessionStore(client=redis)
    session = store.get_or_create(device_id="office-pc")

    store.forget(session.conversation_id)

    assert store.active() == []
    assert redis.data == {}
    assert store.get_or_create(device_id="office-pc").conversation_id != \
        session.conversation_id


def test_a_stored_session_carries_an_expiry():
    """A conversation abandoned for an afternoon should not silently continue
    as though no time passed — "continue" then means something different to
    the user than to FRIDAY."""
    class _Recording(_FakeRedis):
        def __init__(self):
            super().__init__()
            self.ttls = []

        def setex(self, key, ttl, value):
            self.ttls.append(ttl)
            super().setex(key, ttl, value)

    redis = _Recording()
    SessionStore(client=redis, ttl=99).get_or_create(device_id="office-pc")

    assert 99 in redis.ttls


def test_activity_is_tracked_for_idle_policy():
    store = SessionStore(client=_FakeRedis())
    session = store.get_or_create(device_id="office-pc")
    before = session.last_activity

    time.sleep(0.01)
    session.transition(Track.INPUT, InputState.SPEECH)

    assert session.last_activity > before
