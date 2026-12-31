"""Turning what actually happened into events the ledger can hold.

The live half of Phase 2. Workstreams A and B built the belief store, the
lattice and the ledger; Workstream C built the IR and the bridge from an event
to a belief. Nothing in the running system published anything, so all of it
was reachable and none of it was used — the same "built but not live" gap that
had to be closed three times in Phase 1, and the one that makes a phase look
finished while changing nothing.

**Not every tool result is a claim about the world**, and this is the decision
the module exists to make. A health check asserts a state. `run_shell` returns
data. `read_file` returns content, which the ingestion firewall already
handles as quoted text. Recording all three as beliefs would fill the ledger
with output nobody asserted and make it useless — the same failure as quoting
every note in the firewall, where a mechanism that fires on everything carries
no information.

So tools fall into three kinds, DECLARED rather than inferred, for the same
reason exclusivity groups and mission classification are declared: a rule that
guesses from names will eventually decide `delete_everything` is a status
check.

    STATE     the tool's job is to CHECK something  -> OBSERVATION -> belief
    ACTION    the tool's job is to DO something     -> ACTION, no belief
    CONTENT   the tool returns text to read         -> nothing; the firewall
                                                      already quotes it

An ACTION event is published for every call regardless. It costs nothing, it
never becomes a belief, and it is what makes the causal chain readable: "the
belief moved because of the observation, which came from the tool call, which
came from the turn".
"""
from __future__ import annotations

import re

from friday_core.cognition import ir
from friday_core.cognition.bus import bus

#: Tools whose whole job is to report a state. Matched as name fragments
#: because the same check appears under several names across the registry and
#: nine MCP servers.
STATE_TOOLS = (
    "health", "status", "ps", "check", "ping", "battery", "uptime",
    "diagnos", "vram", "residen", "running", "reachable", "connect",
)

#: Tools that change something. Their result is an outcome, not a claim about
#: how the world already was.
ACTION_TOOLS = (
    "open", "launch", "start", "stop", "restart", "kill", "run_shell", "write",
    "save", "delete", "remove", "create", "send", "play", "pause", "set_",
    "update", "install", "deploy", "commit", "push",
)

#: Results that mean the tool did not answer. Recording these as observations
#: would put "error: connection refused" into the ledger as a fact about the
#: world, when it is a fact about the tool.
_FAILED = re.compile(
    r"^\s*(?:error\b|unknown tool\b|traceback|could not\b|failed to\b|"
    r"permission denied\b"
    # "command timed out", "tool docker failed", "connection refused" — the
    # subject comes FIRST in most of these, so anchoring on the verb alone
    # missed them. "command timed out" reached the ledger as a world fact.
    r"|[\w.\-]+\s+(?:timed out|failed|refused|unavailable)\b)", re.I)

#: Long output is content, not a claim, whatever the tool is called. A state
#: check that returns four kilobytes has returned a log.
MAX_CLAIM_CHARS = 400


def classify(name: str) -> str:
    """Which kind of tool this is. `action` is the default.

    Defaulting to ACTION rather than STATE is the safe direction: an action
    misfiled as a state check puts a claim in the ledger that nobody made,
    while a state check misfiled as an action merely fails to record one.
    """
    lowered = (name or "").lower()
    if any(fragment in lowered for fragment in ACTION_TOOLS):
        return "action"
    if any(fragment in lowered for fragment in STATE_TOOLS):
        return "state"
    return "action"


def _entity(name: str) -> str:
    """A dotted entity for a tool, so beliefs about one subject group."""
    return f"tool.{(name or 'unknown').lower()}"


def observe_tool(name: str, args: dict, result, *, risk: str = "R0",
                 trace_id: str = "") -> list:
    """Publish what a tool call means. Returns the events published.

    Never raises: this is bookkeeping alongside a turn, and a failure here
    must cost the record rather than the turn.
    """
    events = []
    try:
        text = "" if result is None else str(result)
        action = ir.Event(type=ir.EventType.ACTION, action=name,
                          entity=_entity(name), value=text[:200],
                          source=f"tool.{name}", trace_id=trace_id,
                          risk=_risk(risk))
        events.append(bus().publish(action))

        if classify(name) != "state":
            return events
        if _FAILED.match(text):
            # A fact about the tool, not about the world.
            return events
        if not text.strip() or len(text) > MAX_CLAIM_CHARS:
            return events

        observation = ir.observation(
            entity=_entity(name), value=text.strip(),
            source=f"tool.{name}", trace_id=trace_id,
        ).because_of(action)
        events.append(bus().publish(observation))
    except Exception:  # noqa: BLE001 — never let bookkeeping break a turn
        pass
    return events


def observe_failure(code: str, detail: str, *, entity: str = "",
                    trace_id: str = "") -> object | None:
    """Publish a classified failure.

    Failures are events about FRIDAY, not about the world, so they never reach
    the ledger — the bridge only folds OBSERVATION and BELIEF_UPDATE. They are
    here because the causal chain is worth having: "the turn produced nothing
    because TTS failed because the device was gone".
    """
    try:
        return bus().publish(ir.Event(
            type=ir.EventType.FAILURE, code=str(code), detail=str(detail)[:400],
            entity=entity or "friday", source="system", trace_id=trace_id))
    except Exception:  # noqa: BLE001
        return None


def observe_turn(outcome: str, *, trace_id: str = "", **attributes) -> object | None:
    """Publish how a turn ended.

    A SIGNAL rather than an OBSERVATION: "this turn was ignored" is a fact
    about FRIDAY's own operation, and putting it in the ledger as a world fact
    would make the ledger a log.
    """
    try:
        return bus().publish(ir.Event(
            type=ir.EventType.SIGNAL, entity="friday.turn", property="outcome",
            value=str(outcome), source="system", trace_id=trace_id,
            detail=", ".join(f"{k}={v}" for k, v in attributes.items())[:200]))
    except Exception:  # noqa: BLE001
        return None


def _risk(level: str):
    try:
        return ir.RiskLevel(str(level))
    except ValueError:
        return None
