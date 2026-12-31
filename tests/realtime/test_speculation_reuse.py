"""P1.3.2, live — a confirmed guess actually becomes the answer.

The preemptive generator shipped first: it started, cancelled, budgeted and
measured speculations, and then threw every confirmed one away. The saving was
real but indirect (ollama's prompt-prefix cache being warm), and the plan said
so rather than claiming the acceptance number.

What blocked reuse was memory, not safety. Returning the guess directly skips
`_turn_loop`, which is the one place the exchange is recorded in
`Brain.messages` — she would answer, and then have no memory of having been
asked. `Brain.accept_speculation` is that missing entry point.

Safety was never the blocker because `Brain.speculate` discards any generation
whose first move is a tool call, so by the time a guess is confirmed there is
nothing left to authorize. Skipping the tool loop is therefore correct rather
than merely convenient — and these tests pin that reasoning, because if
speculate ever stops discarding tool calls this becomes an authorization
bypass.
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from friday.brain import Brain  # noqa: E402
from friday_core.turn import TurnOutput  # noqa: E402

ASSISTANT_SRC = (ROOT / "backend" / "friday" / "assistant.py").read_text()
BRAIN_SRC = (ROOT / "backend" / "friday" / "brain.py").read_text()


def _brain() -> Brain:
    brain = object.__new__(Brain)
    brain.messages = [{"role": "system", "content": "s"}]
    brain.tools = None
    brain._turns = 0
    brain._system = lambda: "s"
    brain._memory_context = lambda t: ""
    brain._habit_hint = lambda t: ""
    brain._want_think = lambda t: False
    brain._learn_async = lambda u, r: None
    brain._ephemeral = []
    return brain


# ── the exchange is remembered ──────────────────────────────────────────────

def test_accepting_a_guess_records_the_question():
    """The whole reason this entry point exists: she would otherwise answer
    and have no memory of having been asked."""
    brain = _brain()

    brain.accept_speculation("is the backend healthy", "yes, it's fine.")

    roles = [m["role"] for m in brain.messages]
    assert "user" in roles
    assert brain.messages[-2]["content"] == "is the backend healthy"


def test_accepting_a_guess_records_the_answer():
    brain = _brain()

    brain.accept_speculation("is the backend healthy", "yes, it's fine.")

    assert brain.messages[-1]["role"] == "assistant"
    assert brain.messages[-1]["content"] == "yes, it's fine."


def test_a_speculated_turn_is_marked_as_one():
    """A reply produced without the tool loop is not the same object as one
    produced with it, and history should not pretend otherwise."""
    brain = _brain()

    brain.accept_speculation("hello", "hi boss.")

    assert brain.messages[-1]["speculative"] is True


def test_the_system_note_still_reaches_the_model():
    brain = _brain()

    brain.accept_speculation("hello", "hi.", extra_system="be brief")

    assert any("be brief" in (m.get("content") or "") for m in brain.messages
               if m["role"] == "system")


# ── the reply obeys the voice contract ──────────────────────────────────────

def test_the_speech_text_is_sanitised():
    """A guess is model output like any other. Skipping the sanitiser would
    let a url reach TTS through the fast path only — a bug that appears only
    when speculation happens to hit."""
    brain = _brain()

    output = brain.accept_speculation("where is it", "it's at https://x.com/a/b")

    assert "http" not in output.speech_text
    assert isinstance(output, TurnOutput)


def test_the_display_text_keeps_the_detail():
    brain = _brain()

    output = brain.accept_speculation("where is it", "it's at https://x.com/a/b")

    assert "x.com" in output.display_text


def test_a_long_guess_is_capped_for_speech():
    brain = _brain()
    long_reply = " ".join(f"sentence number {i}." for i in range(10))

    output = brain.accept_speculation("tell me", long_reply)

    assert len(output.speech_text) < len(long_reply)


def test_an_empty_guess_produces_an_empty_turn_rather_than_raising():
    brain = _brain()

    output = brain.accept_speculation("hello", "")

    assert output.speech_text == ""


# ── skipping the tool loop is safe BECAUSE of what speculate does ───────────

def test_a_speculation_that_wanted_a_tool_never_reaches_here():
    """If speculate ever stops discarding tool calls, accept_speculation
    becomes an authorization bypass. Pinned deliberately."""
    body = BRAIN_SRC[BRAIN_SRC.index("class _Speculation:"):]

    assert "self.wanted_tool = True" in body
    usable = body[body.index("def usable"):body.index("def wait")]
    assert "not self.wanted_tool" in usable


def test_the_assistant_only_uses_a_usable_guess():
    body = ASSISTANT_SRC[ASSISTANT_SRC.index("def _use_speculation"):]
    body = body[:body.index("\n    def ", 10)]

    assert 'getattr(handle, "usable", False)' in body
    assert "wanted a tool" in body


# ── the wiring ──────────────────────────────────────────────────────────────

def test_the_guess_is_settled_before_it_is_used():
    """Acting on it earlier would mean answering an unconfirmed transcript,
    which is the one thing P1.3.2 must never do."""
    assert ASSISTANT_SRC.index("_spec_text = self._use_speculation(text)") < \
        ASSISTANT_SRC.index("self.brain.accept_speculation(")


def test_the_guess_is_consumed_exactly_once():
    """Left set, it would answer the NEXT turn with the previous turn's
    guess."""
    assert "_guess, self._speculated_reply = (" in ASSISTANT_SRC
    assert 'getattr(self, "_speculated_reply", None), None)' in ASSISTANT_SRC


def test_a_turn_with_no_guess_runs_the_normal_path():
    assert "return self.orchestrator.process_turn(" in ASSISTANT_SRC


def test_the_span_records_whether_the_guess_was_used():
    """Otherwise there is no way to tell a fast turn from a lucky one."""
    assert "speculated=bool(_guess)" in ASSISTANT_SRC


def test_the_guessed_reply_still_reaches_tts():
    """It goes through on_sentence like any other reply, so the delivery
    planner, the source gate and the barge monitor all still apply."""
    # Anchored on the speculative branch — there is more than one `produce`.
    section = ASSISTANT_SRC[ASSISTANT_SRC.index("if _guess:"):]
    section = section[:section.index("return self.orchestrator.process_turn")]

    assert "on_sentence(output.speech_text)" in section
