"""P1.3.1 — the draft turn.

Acceptance criterion from plan.exucation.md:

    partial text is observable mid-utterance; commit happens once.

Both halves have teeth. "Observable" is what preemptive generation (P1.3.2),
the interruption path and the HUD all need and currently reimplement around a
bare string. "Once" is the guard against three racing endings — the turn
detector, the max-seconds ceiling, and the barge-in handover — each of which
has historically been its own code path with its own idea of when a turn was
over. Committing twice means answering twice.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from friday_core.realtime.draft import (  # noqa: E402
    DraftAssembler, DraftState, DraftTurn, Revision)


# ── observable mid-utterance ────────────────────────────────────────────────

def test_partial_text_is_readable_while_it_is_still_being_said():
    draft = DraftTurn()

    draft.revise("the back")
    assert draft.text == "the back"
    draft.revise("the backend is")

    assert draft.text == "the backend is"
    assert draft.is_open


def test_partials_replace_rather_than_accumulate():
    """Whisper re-transcribes the whole buffer each pass, so the text can
    shrink or change entirely. Anything that concatenates produces "the back
    the backend the back end is"."""
    draft = DraftTurn()

    draft.revise("the back")
    draft.revise("the backend")
    draft.revise("the back end is")
    draft.revise("the backend is healthy")

    assert draft.text == "the backend is healthy"


def test_the_revision_history_is_kept():
    """How the text got here is evidence: a transcript that kept changing is
    one that anything speculative was speculating on badly."""
    draft = DraftTurn()

    draft.revise("check")
    draft.revise("check docker")

    assert [r.text for r in draft.revisions] == ["check", "check docker"]
    assert all(isinstance(r, Revision) for r in draft.revisions)


def test_an_unchanged_partial_is_not_recorded_as_a_revision():
    """Whisper re-emits identical text constantly; recording it would bury the
    actual changes in noise."""
    draft = DraftTurn()

    assert draft.revise("check docker") is True
    assert draft.revise("check docker") is False
    assert draft.revise("  check docker  ") is False

    assert len(draft.revisions) == 1


def test_stability_is_measurable():
    """The signal preemptive generation needs: text that stopped moving is
    worth speculating on; text still being revised is not."""
    draft = DraftTurn()
    draft.revise("check docker")
    time.sleep(0.02)

    assert draft.stable_for >= 0.02

    draft.revise("check docker logs")
    assert draft.stable_for < 0.02


def test_a_draft_with_no_partials_still_reports_an_age():
    draft = DraftTurn()

    assert draft.stable_for >= 0
    assert draft.age_seconds >= 0


def test_observers_see_every_change():
    draft = DraftTurn()
    seen: list[str] = []
    draft.observe(lambda d: seen.append(d.text))

    draft.revise("one")
    draft.revise("two")

    assert seen == ["one", "two"]


def test_observers_see_the_commit():
    draft = DraftTurn()
    states: list[str] = []
    draft.observe(lambda d: states.append(d.state.value))

    draft.revise("hello")
    draft.commit("hello")

    assert states == ["open", "committed"]


def test_unsubscribing_stops_notifications():
    draft = DraftTurn()
    seen: list[str] = []
    off = draft.observe(lambda d: seen.append(d.text))

    draft.revise("one")
    off()
    draft.revise("two")

    assert seen == ["one"]


def test_a_broken_observer_cannot_stop_the_sentence_being_committed():
    """An observer is a spectator. A HUD that throws must not eat the turn."""
    draft = DraftTurn()
    draft.observe(lambda d: (_ for _ in ()).throw(RuntimeError("hud died")))

    assert draft.revise("hello") is True
    assert draft.commit("hello") is True


def test_the_snapshot_is_serialisable_for_the_hud_and_spans():
    draft = DraftTurn()
    draft.revise("check redis")

    snap = draft.snapshot()

    assert snap["state"] == "open"
    assert snap["text"] == "check redis"
    assert snap["revisions"] == 1
    assert snap["id"].startswith("draft_")


# ── commit happens once ─────────────────────────────────────────────────────

def test_commit_returns_true_only_for_the_call_that_did_it():
    draft = DraftTurn()
    draft.revise("open spotify")

    assert draft.commit("open spotify", reason="turn detector") is True
    assert draft.commit("open spotify", reason="max seconds") is False


def test_a_second_commit_does_not_change_the_text():
    """The whole failure: a later ending overwriting what was already the
    user's turn."""
    draft = DraftTurn()
    draft.commit("open spotify", reason="turn detector")

    draft.commit("open spotify and also", reason="ceiling")

    assert draft.committed_text == "open spotify"
    assert draft.commit_reason == "turn detector"


def test_three_racing_endings_produce_exactly_one_commit():
    """The turn detector, the max-seconds ceiling and the barge-in handover
    all end utterances, from different threads."""
    draft = DraftTurn()
    draft.revise("check docker")
    winners: list[bool] = []
    barrier = threading.Barrier(3)

    def end(reason):
        barrier.wait()
        winners.append(draft.commit("check docker", reason=reason))

    threads = [threading.Thread(target=end, args=(r,))
               for r in ("turn detector", "ceiling", "barge-in")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert winners.count(True) == 1, winners


def test_a_partial_arriving_after_the_commit_is_ignored():
    """It describes audio that has already become a turn. Letting it through
    silently rewrites what the user said."""
    draft = DraftTurn()
    draft.revise("check docker")
    draft.commit("check docker")

    assert draft.revise("check docker logs please") is False
    assert draft.text == "check docker"


def test_committing_without_a_final_transcription_uses_the_best_partial():
    draft = DraftTurn()
    draft.revise("what time is it")

    draft.commit()

    assert draft.committed_text == "what time is it"


def test_the_final_transcription_wins_over_the_partials():
    """Partials come from a fast pass; the final transcription is a better
    one."""
    draft = DraftTurn()
    draft.revise("check dock her")

    draft.commit("check docker")

    assert draft.committed_text == "check docker"


def test_drift_between_the_partials_and_the_final_text_is_visible():
    """Anything that acted on the draft early — preemptive generation above
    all — was speculating on words that turned out wrong."""
    draft = DraftTurn()
    draft.revise("check dock her")
    draft.commit("restart the backend")

    assert draft.drifted is True


def test_an_accurate_partial_does_not_count_as_drift():
    draft = DraftTurn()
    draft.revise("Check Docker")
    draft.commit("check   docker")

    assert draft.drifted is False


def test_an_open_draft_has_not_drifted():
    draft = DraftTurn()
    draft.revise("anything")

    assert draft.drifted is False


def test_duration_is_recorded_on_commit():
    draft = DraftTurn()
    time.sleep(0.01)
    draft.commit("hi")

    assert draft.duration >= 0.01


def test_an_uncommitted_draft_has_no_duration():
    assert DraftTurn().duration is None


# ── abandoning ──────────────────────────────────────────────────────────────

def test_an_abandoned_draft_never_becomes_a_turn():
    """A draft that survives into the next utterance is how she answers
    something said two turns ago."""
    draft = DraftTurn()
    draft.revise("i think we should")

    assert draft.abandon("trailed off") is True
    assert draft.committed is False
    assert draft.commit("i think we should") is False


def test_abandoning_twice_is_reported_honestly():
    draft = DraftTurn()
    draft.abandon("first")

    assert draft.abandon("second") is False
    assert draft.abandon_reason == "first"


def test_a_committed_draft_cannot_be_abandoned():
    draft = DraftTurn()
    draft.commit("open spotify")

    assert draft.abandon("too late") is False
    assert draft.committed is True


# ── the assembler ───────────────────────────────────────────────────────────

def test_only_one_draft_is_ever_in_progress():
    """Two overlapping drafts is two turns from one utterance."""
    assembler = DraftAssembler()
    first = assembler.open()

    second = assembler.open()

    assert first.state is DraftState.ABANDONED
    assert assembler.current is second


def test_a_superseded_draft_says_why_it_was_dropped():
    """Garbage-collecting it in an unknown state is how "why did she ignore
    me?" becomes unanswerable."""
    assembler = DraftAssembler()
    first = assembler.open()
    assembler.open()

    assert "superseded" in first.abandon_reason
    assert assembler.abandoned == 1


def test_the_assembler_exposes_the_text_the_turn_detector_reads():
    assembler = DraftAssembler()
    assembler.open()
    assembler.revise("check redis")

    assert assembler.text == "check redis"


def test_the_text_is_empty_when_nobody_is_speaking():
    assert DraftAssembler().text == ""


def test_a_partial_with_no_draft_open_does_not_resurrect_the_utterance():
    """It describes audio from an utterance that already ended."""
    assembler = DraftAssembler()
    assembler.open()
    assembler.commit("check redis")

    assert assembler.revise("check redis logs") is False
    assert assembler.current is None


def test_committing_clears_the_draft_in_progress():
    assembler = DraftAssembler()
    assembler.open()

    turn = assembler.commit("hello", reason="turn detector")

    assert turn is not None
    assert assembler.current is None
    assert assembler.committed_turns == [turn]


def test_committing_with_nothing_open_is_not_an_error():
    """The second caller in a race losing cleanly."""
    assembler = DraftAssembler()

    assert assembler.commit("hello") is None


def test_the_assembler_survives_a_racing_commit():
    assembler = DraftAssembler()
    assembler.open()
    results = []
    barrier = threading.Barrier(4)

    def end():
        barrier.wait()
        results.append(assembler.commit("check docker"))

    threads = [threading.Thread(target=end) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len([r for r in results if r is not None]) == 1
    assert len(assembler.committed_turns) == 1


def test_abandoning_clears_the_draft_in_progress():
    assembler = DraftAssembler()
    assembler.open()

    assembler.abandon("self-voice")

    assert assembler.current is None
    assert assembler.abandoned == 1


def test_abandoning_nothing_is_not_an_error():
    assert DraftAssembler().abandon("nothing here") is None


def test_committed_turns_accumulate_in_order():
    assembler = DraftAssembler()
    for text in ("first", "second", "third"):
        assembler.open()
        assembler.commit(text)

    assert [t.committed_text for t in assembler.committed_turns] == [
        "first", "second", "third"]
