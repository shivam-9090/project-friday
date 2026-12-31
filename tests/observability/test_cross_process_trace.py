"""P0.1.2 — one trace_id survives the process boundary.

Acceptance criterion from plan.exucation.md:

    a turn initiated on the phone and served by the desktop backend produces
    spans in both processes carrying one trace_id.

The failure mode this closes: a phone-initiated turn and the desktop turn
that served it were two unrelated halves, so "why didn't that work?" could
only ever see one of them. Debugging a handoff meant correlating by
wall-clock and hope.

The subtle part is the thread. `run_in_executor` hands work to a worker
THREAD, and contextvars do not cross into threads — so a trace adopted on the
event loop is simply absent inside the turn unless it is adopted again on the
far side. That is not a detail; without it every span from a WebSocket turn
lands on no trace at all.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT))

from friday_core.observability import (  # noqa: E402
    TraceContext, adopt, current, new_trace, start_trace)
from friday_core.observability.spans import collector, span  # noqa: E402


@pytest.fixture(autouse=True)
def _clean():
    collector().clear()
    yield
    collector().clear()


# ── the wire ────────────────────────────────────────────────────────────────

def test_a_client_supplied_trace_is_adopted_rather_than_replaced():
    """The phone starts the turn; the backend must join that chain, not open
    a second one."""
    from_phone = new_trace(device_id="moto-g54", baggage={"source": "phone"})
    envelope = {"type": "text_command", "text": "hi",
                "trace": from_phone.to_dict()}

    adopted = TraceContext.from_dict(envelope.get("trace"))

    assert adopted is not None
    assert adopted.trace_id == from_phone.trace_id
    assert adopted.device_id == "moto-g54"


def test_a_client_that_sends_no_trace_gets_a_fresh_one():
    adopted = TraceContext.from_dict({}) or new_trace()

    assert adopted.trace_id.startswith("tr_")


def test_a_malformed_trace_does_not_poison_the_turn():
    """A fabricated trace_id would silently split one chain into two."""
    assert TraceContext.from_dict({"trace_id": None}) is None
    assert (TraceContext.from_dict({"trace_id": None}) or new_trace()).trace_id


def test_the_turn_narrows_the_adopted_trace_without_forking_it():
    from_phone = new_trace(device_id="moto-g54")

    narrowed = from_phone.child(turn_id="turn_9", conversation_id="conv_2")

    assert narrowed.trace_id == from_phone.trace_id
    assert narrowed.turn_id == "turn_9"
    assert narrowed.device_id == "moto-g54"


# ── the thread boundary, which is where this actually breaks ────────────────

def test_a_worker_thread_does_not_inherit_the_trace():
    """Pinned so the adopt() in the WS handler reads as necessary rather than
    decorative. This is exactly how a turn ends up with no trace."""
    seen = []

    async def main():
        with start_trace():
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, lambda: seen.append(current()))

    asyncio.run(main())
    assert seen == [None]


def test_adopting_inside_the_worker_keeps_the_turn_on_one_trace():
    """What the WS handler now does."""
    async def main():
        with start_trace() as ctx:
            loop = asyncio.get_running_loop()

            def work(c=ctx):
                with adopt(c):
                    with span("llm.generate", component="brain"):
                        pass
                    return current().trace_id

            return ctx.trace_id, await loop.run_in_executor(None, work)

    expected, actual = asyncio.run(main())

    assert actual == expected
    assert [s.trace_id for s in collector().spans()] == [expected]


def test_spans_from_both_sides_share_one_trace():
    """The acceptance criterion, in miniature: work on the event loop and work
    on the worker thread land on the same chain."""
    async def main():
        phone_trace = new_trace(device_id="moto-g54")
        with adopt(phone_trace):
            with span("ws.receive", component="api"):
                pass
            loop = asyncio.get_running_loop()

            def serve(c=phone_trace):
                with adopt(c):
                    with span("voice.turn", component="assistant") as t:
                        t.set(outcome="spoken")

            await loop.run_in_executor(None, serve)
        return phone_trace.trace_id

    trace_id = asyncio.run(main())
    names = [s.name for s in collector().spans(trace_id)]

    assert set(names) == {"ws.receive", "voice.turn"}


# ── wiring ──────────────────────────────────────────────────────────────────

def test_the_ws_handler_adopts_the_trace_on_the_worker_thread():
    main = (ROOT / "apps" / "api" / "main.py").read_text()
    section = main[main.index("def _run_turn"):main.index("def _run_turn") + 700]

    assert "with adopt(ctx)" in section, (
        "without adopting on the far side, every span from a WS turn is orphaned")


def test_the_reply_hands_the_trace_back_to_the_client():
    """So the next envelope continues the same chain instead of starting a
    third one."""
    main = (ROOT / "apps" / "api" / "main.py").read_text()

    assert 'legacy_msg["trace"] = payload["trace"]' in main


def test_published_events_carry_the_trace():
    main = (ROOT / "apps" / "api" / "main.py").read_text()

    assert '"trace": turn_trace.to_dict()' in main


# ── the two gaps the first live run exposed ────────────────────────────────

def test_the_non_streaming_model_path_is_instrumented():
    """P0.3.2 covered _chat_stream (the voice path) but not _chat — which is
    what every API and WebSocket turn actually uses. Those turns produced no
    model span at all, so their traces came back empty and the endpoint 404'd
    on a trace that had genuinely been served."""
    from unittest.mock import MagicMock, patch

    sys.path.append(str(ROOT / "backend"))
    from friday.brain import Brain

    brain = object.__new__(Brain)
    brain.host, brain.model = "http://x", "m"
    brain.temperature, brain.num_ctx, brain.keep_alive = 0.5, 4096, -1
    brain.think_default = "low"
    brain.tools = MagicMock()
    brain.tools.schemas.return_value = []

    response = MagicMock()
    response.status_code = 200
    response.raise_for_status.return_value = None
    response.json.return_value = {"message": {"content": "hi"},
                                  "done_reason": "stop"}

    with start_trace() as ctx:
        with patch("friday.brain.requests.post", return_value=response):
            brain._chat([{"role": "user", "content": "x"}])

    spans = collector().spans(ctx.trace_id)
    assert [s.name for s in spans] == ["llm.generate"]
    assert spans[0].attributes["streaming"] is False
    assert spans[0].attributes["content_chars"] == 2


def test_api_turns_get_a_root_turn_span():
    """Without one there is nothing for the viewer to list, the doctor to
    count, or regression detection to attribute to a commit."""
    main = (ROOT / "apps" / "api" / "main.py").read_text()
    section = main[main.index("def _run_turn"):main.index("def _run_turn") + 1800]

    assert '_span("voice.turn"' in section
    assert 'channel=' in section, "a text turn must be distinguishable from voice"


def test_a_text_turn_is_not_read_as_a_silent_failure():
    """INV-002 fires when speech text existed and no audio was delivered. A
    text turn owes the user words on a screen, not audio — marking it as
    having speech text would make every API turn look like the silent-turn
    regression."""
    main = (ROOT / "apps" / "api" / "main.py").read_text()
    # The window has to reach past the orchestrator call to the attributes
    # set after it; a shorter slice silently tested nothing.
    start = main.index("def _run_turn")
    section = main[start:main.index("turn_output = await loop.run_in_executor", start)]

    assert "had_speech_text=False" in section
