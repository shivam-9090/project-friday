"""P0.1.1 — trace context primitive.

Acceptance criterion from plan.exucation.md:

    a unit test starts a context, calls three nested functions in different
    modules, and each reads the same trace_id without it being passed as an
    argument. Async tasks inherit it; threads explicitly adopt it.

The "without it being passed as an argument" part is the whole point. FRIDAY
has ~26,000 lines of existing call sites; an observability design that
requires threading a parameter through all of them is one that never lands.
"""
from __future__ import annotations

import asyncio
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT))

from friday_core.observability import (  # noqa: E402
    TraceContext,
    adopt,
    bind,
    current,
    current_or_new,
    new_trace,
    start_trace,
)
from observability import _mod_a  # noqa: E402


# ── the headline acceptance test ────────────────────────────────────────────

def test_three_modules_read_the_same_trace_without_being_passed_it():
    with start_trace() as ctx:
        seen = _mod_a.read_trace_id()      # calls _mod_b, which calls _mod_c

    assert seen == [ctx.trace_id, ctx.trace_id, ctx.trace_id], (
        "each module must see the ambient trace without it being an argument"
    )


def test_outside_a_trace_there_is_no_context():
    assert current() is None


def test_the_context_is_restored_after_the_block():
    with start_trace() as outer:
        with start_trace() as inner:
            assert current().trace_id == inner.trace_id
        assert current().trace_id == outer.trace_id
    assert current() is None


# ── async inheritance ───────────────────────────────────────────────────────

def test_async_tasks_inherit_the_trace():
    async def child():
        return current().trace_id

    async def main():
        with start_trace() as ctx:
            # gather spawns real tasks; each must inherit the context
            results = await asyncio.gather(child(), child(), child())
            return ctx.trace_id, results

    trace_id, results = asyncio.run(main())
    assert results == [trace_id] * 3


def test_a_task_cannot_leak_its_narrowing_back_to_the_parent():
    async def child():
        with bind(turn_id="turn_child"):
            return current().turn_id

    async def main():
        with start_trace(turn_id="turn_parent"):
            inner = await asyncio.create_task(child())
            return inner, current().turn_id

    inner, parent = asyncio.run(main())
    assert inner == "turn_child"
    assert parent == "turn_parent", "a task's bind() must not escape into the parent"


# ── threads must adopt explicitly ───────────────────────────────────────────

def test_a_plain_thread_does_not_inherit_the_trace():
    """Not a bug — a property of contextvars. Pinned so the adopt() discipline
    below is understood as necessary rather than decorative."""
    seen: list[TraceContext | None] = []

    with start_trace():
        t = threading.Thread(target=lambda: seen.append(current()))
        t.start()
        t.join()

    assert seen == [None]


def test_a_thread_that_adopts_stays_on_the_same_trace():
    seen: list[str] = []

    def work(ctx):
        with adopt(ctx):
            seen.append(current().trace_id)

    with start_trace() as ctx:
        t = threading.Thread(target=work, args=(ctx,))
        t.start()
        t.join()

    assert seen == [ctx.trace_id]


def test_adopting_none_is_safe():
    """Callers should not need a branch for "no active trace"."""
    with adopt(None) as ctx:
        assert ctx is None
        assert current() is None


def test_two_threads_on_different_traces_do_not_bleed():
    results: dict[str, str] = {}
    barrier = threading.Barrier(2)

    def work(name, ctx):
        with adopt(ctx):
            barrier.wait()               # force genuine interleaving
            results[name] = current().trace_id

    a, b = new_trace(), new_trace()
    ta = threading.Thread(target=work, args=("a", a))
    tb = threading.Thread(target=work, args=("b", b))
    ta.start(); tb.start(); ta.join(); tb.join()

    assert results == {"a": a.trace_id, "b": b.trace_id}


# ── narrowing ───────────────────────────────────────────────────────────────

def test_bind_narrows_without_changing_the_trace_id():
    with start_trace() as root:
        with bind(turn_id="turn_1", device_id="office-pc") as narrowed:
            assert narrowed.trace_id == root.trace_id
            assert narrowed.turn_id == "turn_1"
            assert narrowed.device_id == "office-pc"
        assert current().turn_id is None


def test_bind_outside_a_trace_creates_one_rather_than_crashing():
    """Instrumentation must never take down a caller that happened to run
    outside a trace."""
    with bind(turn_id="turn_x") as ctx:
        assert ctx.trace_id
        assert ctx.turn_id == "turn_x"


def test_child_merges_baggage_rather_than_replacing_it():
    root = new_trace(baggage={"source": "pc"})
    child = root.child(baggage={"mode": "voice"})

    assert child.baggage == {"source": "pc", "mode": "voice"}
    assert root.baggage == {"source": "pc"}, "the parent must not be mutated"


def test_context_is_immutable():
    ctx = new_trace()
    with pytest.raises(Exception):
        ctx.trace_id = "something-else"  # type: ignore[misc]


def test_current_or_new_reuses_an_active_trace():
    with start_trace() as ctx:
        assert current_or_new().trace_id == ctx.trace_id


def test_current_or_new_creates_one_when_standalone():
    assert current_or_new().trace_id.startswith("tr_")


# ── wire format ─────────────────────────────────────────────────────────────

def test_round_trip_across_a_process_boundary():
    ctx = new_trace(
        session_id="sess_1", turn_id="turn_1", conversation_id="conv_1",
        device_id="moto-g54", baggage={"source": "phone"},
    )

    restored = TraceContext.from_dict(ctx.to_dict())

    assert restored == ctx


def test_the_wire_format_omits_empty_fields():
    """These envelopes travel over WebSocket and Redis on every turn; empty
    keys are pure overhead."""
    payload = new_trace().to_dict()

    assert set(payload) == {"trace_id"}


@pytest.mark.parametrize("payload", [
    None, {}, {"trace_id": ""}, {"trace_id": None}, {"trace_id": 123},
    "not-a-dict", [],
])
def test_an_unusable_payload_yields_none_rather_than_a_fabricated_trace(payload):
    """A fabricated trace_id would silently split one causal chain into two,
    which is worse than admitting the link was lost."""
    assert TraceContext.from_dict(payload) is None


def test_unknown_wire_keys_are_ignored():
    """Forward compatibility: an older process must survive a newer envelope."""
    restored = TraceContext.from_dict(
        {"trace_id": "tr_abc", "some_future_field": "value"}
    )

    assert restored is not None
    assert restored.trace_id == "tr_abc"


def test_trace_ids_are_unique():
    assert len({new_trace().trace_id for _ in range(1000)}) == 1000
