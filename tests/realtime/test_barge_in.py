"""P1.4.1 / P1.4.2 — the cancellation chain, and what history remembers.

Acceptance criteria from plan.exucation.md:

    P1.4.1: audio stops within 250ms of confirmed user speech (measured from
            span timestamps).
    P1.4.2: interrupting mid-reply stores the spoken prefix, not the full
            generated text. A test asserts the unheard remainder is absent
            from history.

`first.talk.md` §9 gives the chain in order:

    user speech detected -> possible interruption -> confirm real speech ->
    stop audio playback -> cancel pending TTS -> cancel unnecessary GPT
    generation -> retain user audio -> new turn

Most of it existed. Two links did not: the generation kept running after a
barge-in, producing an answer nobody would hear on the GPU the next turn was
about to need; and nothing was measured, so a 250ms budget was a wish.

§10 is the memory half. She generated:

    "Docker is healthy. Redis restarted, though, and I think the reason might
     be memory pressure."

You interrupted after "Docker is healthy." History must not claim she told you
about the memory pressure — on the next turn she reasons as though you already
know, and Phase 2 builds beliefs on this history, so a sentence recorded as
said-but-never-heard becomes a fact she is confident you were told.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "tests"))

from conftest import scripted_capture  # noqa: E402
from friday.audio import BargeMonitor  # noqa: E402
from friday.brain import Brain  # noqa: E402

ASSISTANT_SRC = (ROOT / "backend" / "friday" / "assistant.py").read_text()
BRAIN_SRC = (ROOT / "backend" / "friday" / "brain.py").read_text()
AUDIO_SRC = (ROOT / "backend" / "friday" / "audio.py").read_text()


# ── the chain starts on an event, not a poll ────────────────────────────────

def _monitor(frames, **kw):
    kw.setdefault("factor", 2.3)
    kw.setdefault("min_speech", 0.09)
    kw.setdefault("capture", False)
    monitor = BargeMonitor(sample_rate=16000, **kw)
    block = int(monitor.sr * 0.03)
    scripted_capture([np.full((block, 1), rms, dtype=np.float32) for rms in frames],
                     sample_rate=monitor.sr, blocksize=block)
    return monitor


def _interruption_frames():
    return [0.006] * 17 + [0.05] * 20        # seed quiet, then clearly loud


def test_a_confirmed_interruption_fires_the_chain_immediately():
    """Polling `barged` every 40ms spent up to a sixth of the 250ms budget on
    a sleep loop before doing anything at all."""
    monitor = _monitor(_interruption_frames())
    fired = threading.Event()
    monitor.on_barge = fired.set

    monitor._run()

    assert monitor.barged is True
    assert fired.is_set()


def test_the_event_is_set_at_the_same_instant():
    monitor = _monitor(_interruption_frames())

    monitor._run()

    assert monitor.barged_event.is_set()
    assert monitor.barged_at is not None


def test_no_interruption_leaves_the_chain_untouched():
    monitor = _monitor([0.006] * 60)
    fired = threading.Event()
    monitor.on_barge = fired.set

    monitor._run()

    assert monitor.barged is False
    assert not fired.is_set()
    assert monitor.barged_event.is_set() is False


def test_a_failing_callback_does_not_stop_the_capture():
    """The capture is what turns the interruption into the next command. A
    broken cancellation must not cost the user their sentence."""
    monitor = _monitor(_interruption_frames())
    monitor.on_barge = lambda: (_ for _ in ()).throw(RuntimeError("tts died"))

    monitor._run()                      # must not raise

    assert monitor.barged is True


def test_the_caller_no_longer_polls():
    assert "monitor.on_barge = cancel_chain" in ASSISTANT_SRC
    assert "time.sleep(0.04)" not in ASSISTANT_SRC


# ── the chain runs in §9's order ────────────────────────────────────────────

def _chain_body() -> str:
    body = ASSISTANT_SRC[ASSISTANT_SRC.index("def cancel_chain"):]
    return body[:body.index("\n            if monitor:")]


def test_playback_stops_before_the_generation_is_cancelled():
    """Two stages (P1.4.3): stopping audio is immediate and cheap to undo;
    cancelling the generation destroys the answer and waits for the words."""
    body = _chain_body()

    assert body.index("interrupt()") < body.index("cancel_generation")


def test_the_stop_latency_is_recorded_even_if_stopping_throws():
    """Otherwise a TTS fault produces a barge with no measurement at all."""
    body = _chain_body()

    assert "finally:" in body
    assert body.index("finally:") < body.index('barge_span["stopped_ms"]')


def test_the_stop_latency_is_measured():
    """A latency target with no measurement is a wish."""
    assert 'span("barge.cancel"' in ASSISTANT_SRC
    assert "stop_ms=" in ASSISTANT_SRC
    assert "within_budget=" in ASSISTANT_SRC


def test_the_budget_in_the_code_is_the_one_in_the_plan():
    assert "<= 250.0" in ASSISTANT_SRC


def test_the_next_turn_can_still_speak():
    """A cancellation that is never cleared silences her permanently."""
    assert "resume_generation()" in ASSISTANT_SRC


# ── cancelling actually stops the model ─────────────────────────────────────

def _brain() -> Brain:
    brain = object.__new__(Brain)
    brain._cancelled = threading.Event()
    brain._cancel_reason = ""
    brain._live_response = None
    return brain


def test_cancelling_closes_the_streaming_response():
    """Setting a flag alone leaves the tokens coming and merely ignores them —
    the GPU is still busy."""
    brain = _brain()
    closed = threading.Event()
    brain._live_response = MagicMock(close=closed.set)

    brain.cancel_generation("barge-in")

    assert closed.is_set()
    assert brain.cancelled is True
    assert brain._cancel_reason == "barge-in"


def test_cancelling_with_nothing_in_flight_is_harmless():
    brain = _brain()

    brain.cancel_generation()

    assert brain.cancelled is True


def test_a_response_that_cannot_be_closed_does_not_raise():
    brain = _brain()
    brain._live_response = MagicMock(
        close=lambda: (_ for _ in ()).throw(OSError("gone")))

    brain.cancel_generation()           # must not raise

    assert brain.cancelled is True


def test_resuming_clears_the_cancellation():
    brain = _brain()
    brain.cancel_generation("barge-in")

    brain.resume_generation()

    assert brain.cancelled is False
    assert brain._cancel_reason == ""


def test_the_stream_loop_checks_the_cancellation():
    body = BRAIN_SRC[BRAIN_SRC.index("def _stream_once"):]

    assert "if self._cancelled.is_set():" in body
    assert 'done_reason = "cancelled"' in body


def test_a_cancelled_round_does_not_flush_its_buffer_to_tts():
    """Flushing here would feed the speech engine the very words the barge-in
    just cancelled."""
    body = BRAIN_SRC[BRAIN_SRC.index("def _stream_once"):]
    section = body[body.index('if done_reason == "cancelled"'):]

    assert "return full.strip(), calls, done_reason" in section[:600]


def test_a_cancelled_round_is_not_retried_uncapped():
    """The empty-reply retry exists for a budget bug, not for an interruption
    — retrying here regenerates the answer the user just refused."""
    body = BRAIN_SRC[BRAIN_SRC.index("def _chat_stream"):]

    assert body.index('done_reason == "cancelled"') < body.index('done_reason == "length"')


# ── history records what was heard (P1.4.2) ─────────────────────────────────

def _brain_with_history(reply: str) -> Brain:
    brain = _brain()
    brain.messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "how are things"},
        {"role": "assistant", "content": reply},
    ]
    return brain


FULL = ("Docker is healthy. Redis restarted, though, and I think the reason "
        "might be memory pressure.")
HEARD = "Docker is healthy."


def test_the_unheard_remainder_is_absent_from_history():
    """The literal acceptance criterion."""
    brain = _brain_with_history(FULL)

    assert brain.truncate_last_reply(HEARD) is True
    assert brain.messages[-1]["content"] == HEARD
    assert "memory pressure" not in brain.messages[-1]["content"]


def test_the_truncation_is_marked_as_an_interruption():
    """A reply that simply looks terse is indistinguishable from one that was
    cut off, and only one of those means "he did not hear the rest"."""
    brain = _brain_with_history(FULL)
    brain.truncate_last_reply(HEARD)

    assert brain.messages[-1]["interrupted"] is True
    assert brain.messages[-1]["unheard_chars"] > 0


def test_a_reply_that_finished_is_not_truncated():
    brain = _brain_with_history(HEARD)

    assert brain.truncate_last_reply(HEARD) is False
    assert "interrupted" not in brain.messages[-1]


def test_hearing_more_than_was_generated_does_not_truncate():
    """An over-long "heard" string means the bookkeeping is wrong; cutting to
    it would corrupt history in the other direction."""
    brain = _brain_with_history(HEARD)

    assert brain.truncate_last_reply(FULL) is False
    assert brain.messages[-1]["content"] == HEARD


def test_an_empty_history_is_not_an_error():
    brain = _brain()
    brain.messages = [{"role": "system", "content": "s"}]

    assert brain.truncate_last_reply(HEARD) is False


def test_only_the_last_assistant_turn_is_touched():
    brain = _brain()
    brain.messages = [
        {"role": "assistant", "content": "an earlier complete reply"},
        {"role": "user", "content": "and then"},
        {"role": "assistant", "content": FULL},
    ]

    brain.truncate_last_reply(HEARD)

    assert brain.messages[0]["content"] == "an earlier complete reply"


def test_the_voice_loop_truncates_with_what_it_spoke():
    assert '_truncate_to_heard(" ".join(st["spoken"]))' in ASSISTANT_SRC
    assert 'st["spoken"].append(phrase.text)' in ASSISTANT_SRC


def test_the_truncation_never_breaks_a_turn():
    """Bookkeeping must not be able to take the voice loop down."""
    from friday.assistant import Baymax

    stub = object.__new__(Baymax)

    assert stub._truncate_to_heard("anything") is False


def test_a_brain_that_raises_is_tolerated():
    from friday.assistant import Baymax

    stub = object.__new__(Baymax)
    stub.brain = MagicMock(
        truncate_last_reply=lambda h: (_ for _ in ()).throw(RuntimeError("x")))

    assert stub._truncate_to_heard("anything") is False


# ── the interruption still becomes the next turn ────────────────────────────

def test_the_captured_interruption_is_still_retained():
    """The last two links of §9's chain: retain user audio, new turn."""
    assert "_grab_interruption(monitor)" in ASSISTANT_SRC
    assert "_pending_from_proven_barge = True" in ASSISTANT_SRC


# ── a stale confirmation must not cancel the next turn ──────────────────────

def test_a_confirmation_from_a_finished_reply_does_not_cancel_the_next_one():
    """Confirmation waits for the user to stop talking, which routinely
    outlasts the turn that armed it — and a barge fires repeatedly during one
    long utterance, so several are in flight at once.

    Live, that was: a long sentence heard correctly, its turn silently
    cancelled by a leftover confirmation from the PREVIOUS reply, and "sorry,
    blanked for a second — go again?" in answer to something she had
    understood perfectly. The log showed the utterance transcribed in full,
    then `synthesized=0 played=0`.
    """
    body = ASSISTANT_SRC[ASSISTANT_SRC.index("def confirm_chain"):]
    body = body[:body.index("\n            if monitor:")]

    assert "if stop_evt.is_set():" in body
    assert body.index("stop_evt.is_set()") < body.index("cancel_generation")


def test_the_guard_comes_after_the_backchannel_check():
    """A backchannel still has to resume her even if the reply has ended —
    the resume is what makes the audio come back."""
    body = ASSISTANT_SRC[ASSISTANT_SRC.index("def confirm_chain"):]
    body = body[:body.index("\n            if monitor:")]

    assert body.index("_resume_after_backchannel") < body.index("stop_evt.is_set()")


def test_the_reply_marks_itself_finished():
    """`stop_evt` is what tells a late confirmation that its turn is over."""
    assert "stop_evt.set()" in ASSISTANT_SRC
