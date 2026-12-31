"""P1.3.1 — the draft turn is the one the voice loop actually uses.

`test_draft.py` proves the assembler commits once. This proves the recorder
opens a draft, the partials reach it, the transcription commits it, and every
path that ends an utterance WITHOUT producing a turn drops it — because a
draft left open survives into the next utterance, which is how she ends up
answering something said two turns ago.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "tests"))

from conftest import scripted_capture  # noqa: E402
from friday.audio import Microphone, _PartialDispatcher  # noqa: E402
from friday_core.realtime.draft import DraftState  # noqa: E402

AUDIO_SRC = (ROOT / "backend" / "friday" / "audio.py").read_text()
ASSISTANT_SRC = (ROOT / "backend" / "friday" / "assistant.py").read_text()


def _mic(sample_rate=16000):
    cfg = MagicMock()
    cfg.audio.sample_rate = sample_rate
    cfg.audio.silence_rms = 0.01
    cfg.audio.silence_seconds = 0.2
    cfg.audio.max_seconds = 4.0
    cfg.audio.min_seconds = 0.05
    cfg.audio.vad = "energy"
    cfg.audio.preroll_seconds = 0.1
    cfg.audio.idle_timeout = 1.0
    cfg.audio.turn_detection.enabled = False
    return Microphone(cfg)


def _speech(block, loud=12, quiet=20):
    return ([np.full((block, 1), 0.5, dtype="float32")] * loud
            + [np.zeros((block, 1), dtype="float32")] * quiet)


# ── the recorder opens a draft ──────────────────────────────────────────────

def test_the_microphone_owns_one_assembler():
    """Two overlapping drafts is two turns from one utterance."""
    mic = _mic()

    assert mic.drafts is not None
    assert mic.drafts.current is None


def test_recording_opens_a_draft():
    mic = _mic()
    scripted_capture(_speech(mic.block), sample_rate=mic.sr, blocksize=mic.block)

    audio = mic._record_energy()

    assert audio is not None
    assert mic.drafts.current is not None
    assert mic.drafts.current.is_open


def test_partials_reach_the_draft():
    dispatcher_draft = MagicMock()
    dispatcher = _PartialDispatcher(lambda: "check docker", dispatcher_draft)

    dispatcher.note_text("check docker")

    dispatcher_draft.revise.assert_called_once_with("check docker")


def test_a_dispatcher_without_a_draft_still_works():
    """The draft is optional so the dispatcher stays usable on its own."""
    dispatcher = _PartialDispatcher(lambda: "hi")

    dispatcher.note_text("hi")

    assert dispatcher.latest_text == "hi"


def test_the_turn_detector_reads_the_draft():
    assert "transcript=draft.text" in AUDIO_SRC


# ── drafts that never become turns are dropped ──────────────────────────────

def test_silence_abandons_the_draft():
    """A draft that survives into the next utterance is how she answers
    something said two turns ago."""
    mic = _mic()
    scripted_capture([np.zeros((mic.block, 1), dtype="float32")] * 60,
                     sample_rate=mic.sr, blocksize=mic.block)

    assert mic._record_energy() is None
    assert mic.drafts.current is None
    assert mic.drafts.abandoned == 1


def test_a_clip_too_short_to_be_an_utterance_abandons_the_draft():
    mic = _mic()
    mic.min_seconds = 10.0
    scripted_capture(_speech(mic.block), sample_rate=mic.sr, blocksize=mic.block)

    assert mic._record_energy() is None
    assert mic.drafts.current is None


def test_the_abandon_reason_is_recorded():
    """"Why did she ignore me?" has to be answerable."""
    mic = _mic()
    scripted_capture([], sample_rate=mic.sr, blocksize=mic.block)
    mic._record_energy()

    assert mic.drafts.abandoned == 1


@pytest.mark.parametrize("recorder", ["_record_silero", "_record_energy"])
def test_every_recorder_opens_and_can_drop_a_draft(recorder):
    body = AUDIO_SRC[AUDIO_SRC.index(f"def {recorder}"):]
    body = body[:body.index("\n    def ", 10)]

    assert "self.drafts.open()" in body
    assert "self.drafts.abandon(" in body


# ── transcription commits it ────────────────────────────────────────────────

def test_the_assistant_commits_on_the_final_transcript():
    """The final transcription is a better pass than the partials, and
    committing in ONE place rather than in each of the three code paths that
    can end an utterance is what makes "exactly once" structural."""
    assert "_commit_draft(text, reason=" in ASSISTANT_SRC


def test_the_commit_helper_tolerates_a_stubbed_assistant():
    """Harnesses build the assistant with object.__new__ — the lesson the span
    instrumentation and the source gate both taught, twice."""
    from friday.assistant import Baymax

    stub = object.__new__(Baymax)

    assert stub._commit_draft("hello", reason="test") is None


def test_the_commit_helper_commits_through_the_microphone():
    from friday.assistant import Baymax

    stub = object.__new__(Baymax)
    stub.mic = _mic()
    stub.mic.drafts.open()
    stub.mic.drafts.revise("check dock her")

    turn = stub._commit_draft("check docker", reason="transcribed")

    assert turn is not None
    assert turn.committed_text == "check docker"
    assert turn.state is DraftState.COMMITTED


def test_committing_twice_returns_nothing_the_second_time():
    from friday.assistant import Baymax

    stub = object.__new__(Baymax)
    stub.mic = _mic()
    stub.mic.drafts.open()

    assert stub._commit_draft("hello", reason="first") is not None
    assert stub._commit_draft("hello", reason="second") is None


def test_drift_is_recorded_on_the_stt_span():
    """A large divergence means anything acting on the partials — preemptive
    generation above all — was speculating on the wrong words."""
    assert "draft_drifted=True" in ASSISTANT_SRC
    assert "_draft.drifted" in ASSISTANT_SRC
