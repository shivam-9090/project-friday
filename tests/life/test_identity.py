"""P3.1.1 — who FRIDAY is, across every restart, model swap and device.

Acceptance criterion from plan.exucation.md:

    identity survives backend restart, model swap, and device change. Killing
    ollama does not reset identity (L8).

`4th-talk.md` §1:

    Today an AI usually wakes up like this: process starts, loads prompt,
    loads memory, "Hello. Apparently I exist again."

    GPT-OSS crashes? **FRIDAY does not die. Its reasoning engine failed.**

That distinction is not philosophical housekeeping — it decides what the
system does when something breaks. If identity lives in the model, a crashed
ollama is an amnesia event: priorities gone, commitments gone, next turn
starts from "hello". If identity is a durable record and the model is an
organ, a crashed ollama is a missing organ and everything she was doing
survives to be resumed.
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from friday_core.life.identity import (  # noqa: E402
    Identity, SelfState, from_dict)


@pytest.fixture
def path(tmp_path):
    return tmp_path / "self_state.json"


def _established(path) -> Identity:
    identity = Identity(path)
    identity.wake(owner="Shivam", model="gpt-oss:20b", devices=["office-pc"])
    identity.set_priorities(["stabilize continuous voice",
                             "complete mobile runtime"])
    identity.commit("tell him when the tests finish")
    identity.open_loop("phase 3 workstream A")
    return identity


# ── the acceptance criterion ────────────────────────────────────────────────

def test_identity_survives_a_restart(path):
    _established(path)

    restarted = Identity(path)

    assert restarted.state.owner == "Shivam"
    assert restarted.state.current_priorities[0] == "stabilize continuous voice"
    assert len(restarted.state.active_commitments) == 1
    assert len(restarted.state.unfinished_loops) == 1


def test_identity_survives_a_model_swap(path):
    """L8: GPT-OSS is a component inside FRIDAY, not FRIDAY."""
    _established(path)

    swapped = Identity(path)
    swapped.wake(model="llama-3:70b")

    assert swapped.state.owner == "Shivam"
    assert len(swapped.state.active_commitments) == 1
    assert swapped.state.reasoning_model == "llama-3:70b"


def test_the_model_is_recorded_but_is_not_the_identity(path):
    """Swapping it changes one field and nothing else. That is L8 made
    visible rather than asserted."""
    identity = _established(path)
    before = identity.state.as_dict()

    identity.wake(model="llama-3:70b")
    after = identity.state.as_dict()

    changed = {k for k in before
               if before[k] != after.get(k)}
    assert "reasoning_model" in changed
    assert "owner" not in changed
    assert "current_priorities" not in changed
    assert "commitments" not in changed


def test_identity_survives_a_device_change(path):
    _established(path)

    moved = Identity(path)
    moved.wake(devices=["moto-g54"])

    assert moved.state.current_devices == ["moto-g54"]
    assert moved.state.owner == "Shivam"
    assert len(moved.state.active_commitments) == 1


def test_killing_ollama_does_not_reset_anything(path):
    """The scenario the criterion names. Nothing about ollama appears in the
    record except the name of the model, so it cannot take anything with it."""
    identity = _established(path)
    outstanding = len(identity.state.active_commitments)

    # the reasoning organ is gone; the process restarts without one
    after_crash = Identity(path)
    after_crash.wake(model="")

    assert len(after_crash.state.active_commitments) == outstanding
    assert after_crash.state.owner == "Shivam"
    assert after_crash.state.reasoning_model == "gpt-oss:20b"  # last known


# ── the epoch is the continuity ─────────────────────────────────────────────

def test_each_waking_counts(path):
    """A system that cannot tell its four-hundredth start from its first has
    no continuity to speak of."""
    Identity(path).wake()
    Identity(path).wake()
    third = Identity(path)
    third.wake()

    assert third.state.instance_epoch == 3


def test_she_knows_how_long_she_was_gone(path):
    """The first thing worth knowing on waking."""
    identity = Identity(path)
    identity.wake()
    identity.state.last_seen_at = time.time() - 3600
    identity._save()

    woken = Identity(path)
    woken.wake()

    assert 3500 < woken.state.away_seconds < 3700


def test_a_first_waking_was_not_away(path):
    identity = Identity(path)
    identity.wake()

    assert identity.state.away_seconds == 0.0


def test_touching_records_that_she_is_alive(path):
    identity = Identity(path)
    identity.wake()
    identity.state.last_seen_at = 0

    identity.touch()

    assert time.time() - identity.state.last_seen_at < 5


# ── commitments and open loops ──────────────────────────────────────────────

def test_a_commitment_outlives_the_turn_that_made_it(path):
    identity = Identity(path)
    identity.wake()
    identity.commit("tell him when the tests finish", conversation_id="conv_1")

    assert Identity(path).state.active_commitments[0].conversation_id == "conv_1"


def test_completing_a_commitment_retires_it(path):
    identity = Identity(path)
    identity.wake()
    commitment = identity.commit("tell him when the tests finish")

    assert identity.complete(commitment.id) is True
    assert identity.state.active_commitments == []
    assert len(identity.state.commitments) == 1     # kept, not deleted


def test_completing_it_twice_is_reported_honestly(path):
    identity = Identity(path)
    identity.wake()
    commitment = identity.commit("x")
    identity.complete(commitment.id)

    assert identity.complete(commitment.id) is False


def test_an_overdue_commitment_is_visible(path):
    identity = Identity(path)
    identity.wake()
    commitment = identity.commit("x", due=time.time() - 60)

    assert commitment.overdue is True


def test_a_completed_commitment_is_never_overdue(path):
    identity = Identity(path)
    identity.wake()
    commitment = identity.commit("x", due=time.time() - 60)
    identity.complete(commitment.id)

    assert commitment.overdue is False


def test_an_open_loop_is_not_a_commitment(path):
    """Nobody promised it — but leaving it invisible is how work quietly
    disappears."""
    identity = Identity(path)
    identity.wake()
    loop = identity.open_loop("phase 3 workstream A", detail="2 of 10 done")

    assert identity.state.unfinished_loops[0].detail == "2 of 10 done"
    assert identity.close_loop(loop.id) is True
    assert identity.state.unfinished_loops == []


# ── devices ─────────────────────────────────────────────────────────────────

def test_devices_attach_and_detach(path):
    identity = Identity(path)
    identity.wake(devices=["office-pc"])

    identity.attach_device("earbuds")
    identity.attach_device("earbuds")        # idempotent
    identity.detach_device("office-pc")

    assert identity.state.current_devices == ["earbuds"]


def test_detaching_something_absent_is_not_an_error(path):
    identity = Identity(path)
    identity.wake()

    identity.detach_device("never-attached")


# ── the record on disk ──────────────────────────────────────────────────────

def test_a_corrupt_file_is_refused_rather_than_replaced(path):
    """Waking as a default FRIDAY with epoch 0 while a file on disk says
    otherwise silently discards everything outstanding."""
    path.write_text("{ this is not json", encoding="utf-8")

    identity = Identity(path)

    assert identity.corrupt is True


def test_a_payload_with_no_identity_is_refused():
    assert from_dict({"instance_epoch": 5}) is None
    assert from_dict(None) is None
    assert from_dict("FRIDAY") is None


def test_malformed_commitments_are_dropped_not_guessed():
    state = from_dict({"identity": "FRIDAY",
                       "commitments": [{"what": "real"}, {"nope": 1}, "x"]})

    assert [c.what for c in state.commitments] == ["real"]


def test_the_write_is_atomic(path):
    """A half-written self state survives the restart it was supposed to
    survive and comes back as a corrupt identity — the one failure this file
    exists to prevent."""
    source = (ROOT / "friday_core" / "life" / "identity.py").read_text()

    assert "os.replace" in source
    assert "mkstemp" in source


def test_the_record_is_a_plain_file(path):
    """Identity must survive things that take Redis and Postgres with them. A
    durable record that depends on a service is durable exactly as far as that
    service."""
    identity = Identity(path)
    identity.wake(owner="Shivam")

    assert json.loads(path.read_text())["owner"] == "Shivam"


def test_a_failed_write_does_not_break_the_boot(path):
    """Bookkeeping must never be the reason she does not start."""
    identity = Identity(path)
    identity.path = Path("/proc/definitely/not/writable/self_state.json")

    identity.wake(owner="Shivam")          # must not raise


# ── what she says about herself ─────────────────────────────────────────────

def test_she_can_describe_herself_from_the_record(path):
    identity = _established(path)

    description = identity.state.describe()

    assert "epoch 1" in description
    assert "working for Shivam" in description
    assert "stabilize continuous voice" in description
    assert "1 commitment(s) and 1 open loop(s) outstanding" in description


def test_the_description_is_assembled_not_written(path):
    """Same rule as the ledger and interoception: this is derivable, and a
    model's sentence about it would be a guess about facts we hold exactly."""
    import ast

    source = (ROOT / "friday_core" / "life" / "identity.py").read_text()
    names = {n.attr for n in ast.walk(ast.parse(source))
             if isinstance(n, ast.Attribute)}

    for forbidden in ("respond", "simple_chat", "chat", "generate"):
        assert forbidden not in names


def test_a_fresh_identity_still_describes_itself():
    assert SelfState().describe()
