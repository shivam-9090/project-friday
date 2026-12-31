"""P1.3.2 — the speculation path cannot take an action, and cannot run away.

`test_preemptive.py` proves the budget arithmetic. This proves the three
properties that make the feature safe to ship rather than merely fast:

    speculative output is never spoken until the words are confirmed
    speculation is side-effect free — no execution path exists in it
    a guess for a turn that never became a command is cancelled

The middle one is the reason `Brain.speculate` sends tool schemas but contains
no execution code: the model must behave exactly as it would on the real turn,
or the guess is about a different question — but a speculative `run_shell` is
a real action on a sentence that was never said.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

BRAIN_SRC = (ROOT / "backend" / "friday" / "brain.py").read_text()
ASSISTANT_SRC = (ROOT / "backend" / "friday" / "assistant.py").read_text()
AUDIO_SRC = (ROOT / "backend" / "friday" / "audio.py").read_text()


def _speculation_source() -> str:
    body = BRAIN_SRC[BRAIN_SRC.index("class _Speculation:"):]
    return body


# ── side-effect freedom is structural ───────────────────────────────────────

def test_the_speculation_path_contains_no_tool_execution():
    """Not "we remember not to call tools" — there is nothing there to call."""
    body = _speculation_source()

    for forbidden in ("self.tools.call", "tools.run", "execute(", "dispatch_tool"):
        assert forbidden not in body, f"speculation can reach {forbidden}"


def test_a_guess_that_wants_a_tool_is_void():
    body = _speculation_source()

    assert "self.wanted_tool = True" in body
    assert "wanted_tool" in body[body.index("def usable"):]


def test_the_tool_schemas_are_still_sent():
    """Withholding them would make the model behave differently from the real
    turn, so the guess would be about a different question."""
    body = _speculation_source()

    assert '"tools": brain.tools.schemas()' in body


def test_a_speculation_that_errored_is_not_an_answer():
    body = _speculation_source()
    usable = body[body.index("def usable"):body.index("def wait")]

    assert "self.error is None" in usable
    assert "self.text.strip()" in usable


# ── cancellation must actually free the GPU ─────────────────────────────────

def test_cancelling_closes_the_http_response():
    """A "cancelled" generation still streaming tokens has not been cancelled,
    it has been ignored, and it is still holding the GPU."""
    body = _speculation_source()
    cancel = body[body.index("def cancel"):body.index("@property")]

    assert "self._close()" in cancel
    assert "resp.close()" in body


def test_the_stream_loop_checks_for_cancellation():
    body = _speculation_source()

    assert "if self._cancelled.is_set():" in body


# ── it must not evict the resident model ────────────────────────────────────

def test_the_speculation_uses_the_same_context_size():
    """ollama keys a loaded model on num_ctx, so a different one is a
    different instance — every speculation would evict the resident model and
    reload it, which is the bug simple_chat already had to fix."""
    body = _speculation_source()

    assert '"num_ctx": brain.num_ctx' in body


def test_the_speculation_keeps_the_model_alive():
    assert '"keep_alive": brain.keep_alive' in _speculation_source()


# ── the assistant wiring ────────────────────────────────────────────────────

def test_the_microphone_ticks_and_the_assistant_decides():
    """The microphone is the only thing running at frame rate during capture,
    but whether a stable transcript is worth GPU is not its business."""
    assert "self.on_draft_stable = None" in AUDIO_SRC
    assert "self.mic.on_draft_stable = self._maybe_speculate" in ASSISTANT_SRC


def test_a_failing_speculation_cannot_end_the_users_sentence():
    """It is an optimisation. It gets no vote on when the turn is over."""
    body = AUDIO_SRC[AUDIO_SRC.index("if self.on_draft_stable is not None"):]
    body = body[:400]

    assert "except Exception" in body


def test_the_guess_is_settled_where_the_turn_becomes_real():
    """Confirming anywhere else lets a speculation outlive the sentence it was
    guessing at, cancelled by nobody."""
    assert "_spec_text = self._use_speculation(text)" in ASSISTANT_SRC


def test_an_ignored_turn_cancels_the_guess():
    """Otherwise a speculation started mid-utterance keeps generating after
    the utterance was rejected as self-echo — GPU spent on an answer nobody
    will ever hear."""
    assert '_abandon_speculation("the turn was ignored")' in ASSISTANT_SRC
    assert '_abandon_speculation("no wake word")' in ASSISTANT_SRC


def test_speculation_failure_never_blocks_startup():
    section = ASSISTANT_SRC[ASSISTANT_SRC.index("from friday_core.realtime.preemptive"):]
    section = section[:400]

    assert "except Exception" in section
    assert "self._preemptive = None" in section


# ── the assistant helpers, against a stub ───────────────────────────────────

class _Handle:
    def __init__(self, text="the backend is healthy", usable=True, finished=True):
        self.text = text
        self.usable = usable
        self._finished = finished

    def wait(self, timeout=0.0):
        return self._finished

    def cancel(self):
        self.cancelled = True


def _stub():
    from friday.assistant import Baymax
    from friday_core.realtime.preemptive import PreemptiveGenerator

    stub = object.__new__(Baymax)
    stub._preemptive = PreemptiveGenerator(runner=lambda text: _Handle())
    return stub


def test_a_confirmed_finished_guess_is_returned():
    stub = _stub()
    stub._preemptive.maybe_start("is the backend healthy", stable_for=0.3)

    assert stub._use_speculation("is the backend healthy") == "the backend is healthy"


def test_a_guess_still_generating_is_not_an_answer():
    """Waiting on it here would spend the very time it was meant to save."""
    from friday_core.realtime.preemptive import PreemptiveGenerator

    stub = _stub()
    stub._preemptive = PreemptiveGenerator(
        runner=lambda text: _Handle(finished=False))
    stub._preemptive.maybe_start("is the backend healthy", stable_for=0.3)

    assert stub._use_speculation("is the backend healthy") is None


def test_a_guess_that_wanted_a_tool_is_not_used():
    from friday_core.realtime.preemptive import PreemptiveGenerator

    stub = _stub()
    stub._preemptive = PreemptiveGenerator(
        runner=lambda text: _Handle(usable=False))
    stub._preemptive.maybe_start("open spotify for me", stable_for=0.3)

    assert stub._use_speculation("open spotify for me") is None


def test_a_guess_about_different_words_is_not_used():
    stub = _stub()
    stub._preemptive.maybe_start("is the backend healthy", stable_for=0.3)

    assert stub._use_speculation("is redis healthy") is None


def test_the_helpers_tolerate_a_stubbed_assistant():
    """object.__new__ again — the lesson three separate features have now
    taught."""
    from friday.assistant import Baymax

    stub = object.__new__(Baymax)

    assert stub._use_speculation("anything") is None
    stub._abandon_speculation("no generator")       # must not raise
    stub._maybe_speculate(MagicMock())              # must not raise


# ── telemetry ───────────────────────────────────────────────────────────────

def test_the_doctor_shows_the_discards_next_to_the_saving():
    """A hit rate reported without its misses is how a feature that costs more
    than it saves looks excellent in its own telemetry."""
    from friday_core.observability.doctor import speculation_lines

    text = "\n".join(speculation_lines({
        "attempts": 10, "hits": 4, "misses": 6, "refused": 2,
        "hit_rate": 0.4, "mean_saved_ms": 180.0, "enabled": True}))

    assert "Discarded       6" in text
    assert "Refused         2" in text
    assert "per attempt" in text


def test_the_doctor_says_when_speculation_switched_itself_off():
    from friday_core.observability.doctor import speculation_lines

    text = "\n".join(speculation_lines({
        "attempts": 12, "hits": 1, "misses": 11, "refused": 0,
        "hit_rate": 0.08, "mean_saved_ms": 10.0, "enabled": False,
        "disabled_reason": "hit rate 8% below 35%"}))

    assert "OFF" in text
    assert "8%" in text


def test_nothing_is_reported_before_anything_was_tried():
    from friday_core.observability.doctor import speculation_lines

    assert speculation_lines({"attempts": 0}) == []
    assert speculation_lines(None) == []


def test_the_saving_reaches_the_span():
    assert "speculation_saved_ms" in ASSISTANT_SRC
    assert "speculation_hit=" in ASSISTANT_SRC


# ── config ──────────────────────────────────────────────────────────────────

def test_the_shipped_config_bounds_the_spend():
    import yaml

    cfg = yaml.safe_load((ROOT / "backend" / "config.yaml").read_text())
    pre = cfg["audio"]["preemptive"]

    assert pre["max_concurrent"] == 1
    assert 0 < pre["min_hit_rate"] < 1
    assert pre["warmup"] >= 5
    assert pre["min_words"] >= 2
