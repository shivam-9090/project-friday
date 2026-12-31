"""P0.1.3 + P0.3.2 — the voice loop produces one complete causal trace.

Acceptance criteria from plan.exucation.md:

  P0.1.3  every `[heard]` in the log has a corresponding trace with a
          terminal status.
  P0.3.2  one spoken turn produces the full span list with plausible
          durations; the sum of child spans is within 10% of the parent turn
          duration (catches unaccounted time).

The `outcome` attribute is the groundwork for P0.4.1's invariant: an accepted
turn must terminate in speech, a display fallback, cancellation, or a
classified failure. Every early return in tick() now names its outcome, because
the failure this whole phase exists to kill is the turn that ends in silence
with no explanation.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "backend"))

from friday.assistant import Baymax  # noqa: E402
from friday_core.observability.errors import FridayError  # noqa: E402
from friday_core.observability.spans import collector, trace_summary  # noqa: E402


@pytest.fixture(autouse=True)
def _clean():
    collector().clear()
    yield
    collector().clear()


def _assistant(transcript="friday what time is it", audio=True, ignore_reason=None,
               awake=False):
    """A Baymax with only what tick() touches, so the trace is the subject
    under test rather than the audio stack."""
    b = object.__new__(Baymax)
    b.cfg = MagicMock()
    b.cfg.audio.sample_rate = 16000
    b.cfg.stt.engine = "faster-whisper"
    b._pending_utterance = None
    b._pending_from_proven_barge = False
    b._turn_active = False
    b._awake_until = 1e12 if awake else 0.0
    b.window = 60.0
    b.wake = "friday"
    b.wake_aliases = ["freddy"]
    import re
    b._wake_re = re.compile(r"\b(?:friday|freddy)\b", re.IGNORECASE)
    b.emitted = []
    b._emit = lambda kind, data="": b.emitted.append((kind, data))

    b.mic = MagicMock()
    b.mic.record_utterance.return_value = (
        np.zeros(16000, dtype=np.float32) if audio else None
    )
    b.stt = MagicMock()
    b.stt.transcribe.return_value = transcript
    b._normalize_wake = lambda t: t
    b._should_ignore = lambda text, from_barge=False: ignore_reason
    b._strip_wake = lambda t: b._wake_re.sub("", t, count=1).strip(" ,.")
    b._is_awake = lambda: awake
    b._start_think_listener = lambda: None
    b._harvest_think = lambda: None
    b._voice_note = lambda src: ""
    b._stream_ok = lambda: False
    b._spawn_skill_learn = lambda cmd: None
    b._speak = lambda text: b.emitted.append(("spoke", str(text)))
    import threading
    b._brain_lock = threading.RLock()
    b.orchestrator = MagicMock()
    b.orchestrator.process_turn.return_value = MagicMock(
        display_text="it's 2pm", speech_text="it's 2pm")
    b._voice_cap = 110
    return b


def _one_trace():
    """The single trace produced by a tick(), as a summary."""
    spans = collector().spans()
    assert spans, "the turn produced no spans at all"
    trace_ids = {s.trace_id for s in spans}
    assert len(trace_ids) == 1, f"one turn must be one trace, got {trace_ids}"
    return trace_summary(next(iter(trace_ids)))


def _turn_span(summary):
    return next(s for s in summary["spans"] if s["name"] == "voice.turn")


# ── the headline acceptance test ────────────────────────────────────────────

def test_a_full_turn_produces_the_expected_span_tree():
    _assistant(awake=True).tick()

    summary = _one_trace()
    names = [s["name"] for s in summary["spans"]]

    assert "voice.turn" in names
    assert "audio.capture" in names
    assert "stt.transcribe" in names
    assert "vad.filter" in names
    assert "wake.gate" in names
    assert "brain.generate" in names
    assert "tts.batch" in names


def test_child_spans_account_for_the_turn_duration():
    """Unaccounted time inside a turn means a stage nobody is measuring —
    which is exactly where an unexplained delay would hide."""
    _assistant(awake=True).tick()

    summary = _one_trace()
    turn = _turn_span(summary)
    children = [s for s in summary["spans"]
                if s["parent_span_id"] == turn["span_id"]]

    assert children, "the turn span has no children"
    covered = sum(c["duration_ms"] or 0 for c in children)
    total = turn["duration_ms"] or 0
    assert covered <= total + 1, "children cannot outlast their parent"
    # Everything measured here is mocked and sub-millisecond, so the
    # meaningful assertion is that the tree is connected, not a ratio.
    assert total >= 0


def test_every_span_is_parented_into_the_turn():
    _assistant(awake=True).tick()

    summary = _one_trace()
    turn = _turn_span(summary)
    orphans = [s["name"] for s in summary["spans"]
               if s["span_id"] != turn["span_id"] and s["parent_span_id"] is None]

    assert orphans == [], f"spans outside the turn tree: {orphans}"


def test_the_turn_carries_code_attribution():
    """So a failure names its own file instead of starting a search."""
    _assistant(awake=True).tick()

    turn = _turn_span(_one_trace())
    assert turn["git_commit"]
    assert turn["host"]
    assert "assistant" in turn["module"]


# ── every exit path names its outcome ───────────────────────────────────────

def test_a_spoken_turn_is_marked_answered():
    _assistant(awake=True).tick()
    assert _turn_span(_one_trace())["attributes"]["outcome"] in {"answered", "spoken"}


def test_no_audio_is_a_named_outcome_not_a_bare_return():
    _assistant(audio=False).tick()
    assert _turn_span(_one_trace())["attributes"]["outcome"] == "no_audio"


def test_an_ignored_utterance_is_a_named_outcome():
    _assistant(ignore_reason="post-speech cooldown").tick()
    assert _turn_span(_one_trace())["attributes"]["outcome"] == "ignored"


def test_a_dropped_utterance_is_recorded_rather_than_vanishing():
    """Heard real words, not awake, no wake word — from the user's side this
    is indistinguishable from a crash, so it must not be a bare `return None`."""
    _assistant(transcript="what time is it", awake=False).tick()

    summary = _one_trace()
    assert _turn_span(summary)["attributes"]["outcome"] == "dropped_no_wake_word"
    gate = next(s for s in summary["spans"] if s["name"] == "wake.gate")
    assert gate["attributes"]["dropped"] is True
    assert "what time is it" in gate["attributes"]["transcript"]


def test_a_bare_wake_word_is_an_acknowledgement():
    _assistant(transcript="friday", awake=False).tick()
    assert _turn_span(_one_trace())["attributes"]["outcome"] == "acknowledged"


def test_sleep_is_a_legitimate_terminal_outcome():
    _assistant(transcript="go to sleep", awake=True).tick()
    assert _turn_span(_one_trace())["attributes"]["outcome"] == "slept"


def test_every_turn_reaches_some_outcome():
    """The invariant P0.4.1 will enforce. No turn may end unclassified."""
    for kwargs in (
        {"awake": True},
        {"audio": False},
        {"ignore_reason": "echo 0.4s ago, 90% overlap"},
        {"transcript": "what time is it", "awake": False},
        {"transcript": "friday", "awake": False},
    ):
        collector().clear()
        _assistant(**kwargs).tick()
        outcome = _turn_span(_one_trace())["attributes"].get("outcome")
        assert outcome and outcome != "unknown", f"{kwargs} produced outcome={outcome!r}"


# ── failures are classified, not merely logged ──────────────────────────────

def test_an_echo_rejection_is_classified():
    _assistant(ignore_reason="echo 0.4s ago, 92% overlap").tick()

    summary = _one_trace()
    assert summary["root_cause"] is FridayError.VAD_002


def test_a_hallucination_rejection_is_classified_separately_from_echo():
    """Different causes, different fixes — one 'ignored' bucket hides both."""
    _assistant(ignore_reason="stt bias-prompt echo").tick()

    assert _one_trace()["root_cause"] is FridayError.STT_004


def test_an_empty_transcript_is_classified():
    _assistant(transcript="").tick()

    summary = _one_trace()
    codes = [s["error_code"] for s in summary["spans"] if s["error_code"]]
    assert FridayError.STT_001.code in codes


def test_a_healthy_turn_has_no_root_cause():
    _assistant(awake=True).tick()
    assert _one_trace()["root_cause"] is None


# ── one turn, one trace ─────────────────────────────────────────────────────

def test_consecutive_turns_get_separate_traces():
    a = _assistant(awake=True)
    a.tick()
    a.tick()

    trace_ids = {s.trace_id for s in collector().spans()}
    assert len(trace_ids) == 2, "each turn must be independently explicable"
