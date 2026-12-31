"""Phase 2, live — what actually happens becomes events the ledger can hold.

Workstreams A and B built the belief store, the lattice and the ledger.
Workstream C built the IR and the bridge from an event to a belief. Nothing in
the running system published anything, so all of it was reachable and none of
it was used — the same "built but not live" gap that had to be closed three
times in Phase 1, and the one that makes a phase look finished while changing
nothing.

The decision this module exists to make is which tool results are CLAIMS. A
health check asserts a state. `run_shell` returns data. `read_file` returns
content, which the ingestion firewall already quotes. Recording all three as
beliefs would fill the ledger with output nobody asserted and make it useless
— the same failure as quoting every note in the firewall, where a mechanism
that fires on everything carries no information.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from friday_core import epistemics  # noqa: E402
from friday_core.cognition import bridge, ir  # noqa: E402
from friday_core.cognition import bus as bus_module  # noqa: E402
from friday_core.cognition.observe import (  # noqa: E402
    MAX_CLAIM_CHARS, classify, observe_failure, observe_tool, observe_turn)


@pytest.fixture(autouse=True)
def _clean():
    epistemics.reset()
    bus_module.reset()
    yield
    epistemics.reset()
    bus_module.reset()


def _types():
    return [e.type for e in bus_module.bus().recent()]


# ── a state check becomes a belief ──────────────────────────────────────────

def test_a_health_check_reaches_the_ledger():
    """The whole point of wiring it in: a tool checks something, and what it
    found is in the ledger with the standing of an observation."""
    bridge.install()

    observe_tool("docker_health", {}, "backend: healthy, redis: healthy")

    entries = epistemics.ledger().entries()
    assert [e.what for e in entries] == ["tool.docker_health"]
    assert entries[0].authority_label == "SYSTEM_OBSERVATION"


def test_the_observation_is_caused_by_the_action():
    """"The belief moved because of the observation, which came from the tool
    call" — the chain is the reason ACTION is published at all."""
    events = observe_tool("docker_health", {}, "healthy")

    action, observation = events
    assert observation.caused_by == action.id
    assert bus_module.bus().chain(observation.id) == [action, observation]


def test_the_trace_travels_with_it():
    """Phase 0's causal record and Phase 2's belief record are about the same
    turn, and joining them after the fact is impossible without this."""
    events = observe_tool("docker_health", {}, "healthy", trace_id="tr_42")

    assert all(e.trace_id == "tr_42" for e in events)


# ── what must NOT become a belief ───────────────────────────────────────────

def test_an_action_does_not_become_a_claim_about_the_world():
    """Opening spotify is an outcome, not a fact about how the world already
    was."""
    bridge.install()

    observe_tool("open_app", {"name": "spotify"}, "opened spotify")

    assert epistemics.ledger().entries() == []
    assert _types() == [ir.EventType.ACTION]


def test_a_failed_check_is_a_fact_about_the_tool_not_the_world():
    """"error: connection refused" in the ledger as a world fact is worse than
    nothing — it is a claim nobody made, attributed to an observation."""
    bridge.install()

    observe_tool("redis_health", {}, "error: connection refused")

    assert epistemics.ledger().entries() == []


@pytest.mark.parametrize("result", [
    "Error: unknown tool", "traceback (most recent call last):",
    "could not connect", "failed to reach the host", "permission denied",
    "command timed out",
])
def test_failure_shaped_results_are_not_claims(result):
    bridge.install()

    observe_tool("service_health", {}, result)

    assert epistemics.ledger().entries() == []


def test_a_long_dump_is_content_not_a_claim():
    """A state check that returns four kilobytes has returned a log."""
    bridge.install()

    observe_tool("docker_ps_check", {}, "x" * (MAX_CLAIM_CHARS + 1))

    assert epistemics.ledger().entries() == []


def test_an_empty_result_is_not_a_claim():
    bridge.install()

    observe_tool("service_health", {}, "   ")

    assert epistemics.ledger().entries() == []


# ── classification is declared, and defaults to the safe side ───────────────

@pytest.mark.parametrize("name", ["docker_health", "service_status",
                                  "battery_check", "vram_residency",
                                  "ping_host", "is_running"])
def test_checking_tools_are_state_tools(name):
    assert classify(name) == "state"


@pytest.mark.parametrize("name", ["open_app", "run_shell", "save_document",
                                  "delete_file", "restart_backend",
                                  "send_message", "install_package"])
def test_doing_tools_are_action_tools(name):
    assert classify(name) == "action"


def test_an_unknown_tool_defaults_to_action():
    """The safe direction: an action misfiled as a state check puts a claim in
    the ledger that nobody made, while a state check misfiled as an action
    merely fails to record one."""
    assert classify("frobnicate") == "action"
    assert classify("") == "action"


def test_a_doing_verb_wins_over_a_checking_word():
    """"restart_health_service" restarts something. Reading it as a check
    would record its output as a fact about the world."""
    assert classify("restart_health_service") == "action"


# ── failures and turn outcomes are about FRIDAY, not the world ──────────────

def test_a_failure_never_reaches_the_ledger():
    """Failures are events about FRIDAY. The bridge only folds OBSERVATION and
    BELIEF_UPDATE, and that is deliberate."""
    bridge.install()

    observe_failure("TTS-002", "kokoro produced no audio", trace_id="tr_1")

    assert epistemics.ledger().entries() == []
    assert _types() == [ir.EventType.FAILURE]


def test_a_failure_is_still_on_the_bus_for_the_chain():
    """"The turn produced nothing because TTS failed" is worth having."""
    event = observe_failure("TTS-002", "no audio", trace_id="tr_1")

    assert event.code == "TTS-002"
    assert event.trace_id == "tr_1"


def test_a_turn_outcome_is_a_signal_not_an_observation():
    """"This turn was ignored" is a fact about FRIDAY's operation. In the
    ledger as a world fact it would make the ledger a log."""
    bridge.install()

    observe_turn("ignored", trace_id="tr_1")

    assert _types() == [ir.EventType.SIGNAL]
    assert epistemics.ledger().entries() == []


# ── bookkeeping never breaks a turn ─────────────────────────────────────────

def test_a_broken_bus_does_not_raise():
    """This runs alongside a live turn. A failure here must cost the record,
    not the turn."""
    class Exploding:
        def publish(self, event):
            raise RuntimeError("bus is gone")

    import friday_core.cognition.observe as observe

    original = observe.bus
    observe.bus = lambda: Exploding()
    try:
        assert observe_tool("docker_health", {}, "healthy") == []
        assert observe_failure("X", "y") is None
        assert observe_turn("answered") is None
    finally:
        observe.bus = original


def test_an_unserialisable_result_does_not_raise():
    class Weird:
        def __str__(self):
            raise RuntimeError("no")

    assert observe_tool("docker_health", {}, Weird()) == []


def test_an_unknown_risk_level_is_dropped_rather_than_guessed():
    events = observe_tool("open_app", {}, "done", risk="R9")

    assert events[0].risk is None


# ── the wiring ──────────────────────────────────────────────────────────────

def test_every_tool_call_publishes():
    source = (ROOT / "backend" / "friday" / "tools.py").read_text()
    body = source[source.index("result = self._run_maybe_detached"):]
    body = body[:body.index("# 4.")]

    assert "observe_tool(" in body
    assert "except Exception" in body


def test_the_tool_publish_happens_after_the_risk_gate():
    """An event published before authorization would record an action that may
    never have been allowed to happen."""
    source = (ROOT / "backend" / "friday" / "tools.py").read_text()

    assert source.index("REQUIRES_CONFIRMATION") < source.index("observe_tool(")


def test_the_turn_outcome_is_published():
    source = (ROOT / "backend" / "friday" / "assistant.py").read_text()
    body = source[source.index('turn.attributes.setdefault('):]
    body = body[:body.index("return reply")]

    assert "observe_turn(" in body
    assert "except Exception" in body
