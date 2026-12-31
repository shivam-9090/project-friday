"""P0.6.2 — which commit broke it.

Acceptance criterion from plan.exucation.md:

    replaying a known-bad commit range identifies the correct introducing
    commit.

The known-bad range used here is real, from this repository's own history:

    c908dea  removed a bogus "no playable audio" TTS error — and with it the
             only thing that triggered the batch retry that actually speaks
    7cd22fc  (unrelated)
    8790eac  fixed the resulting silence

So c908dea is the first-bad commit, its parent is the last-good one, and the
file it touched that sits on the failing path is backend/friday/tts.py. That
is a case with a known answer rather than one invented to be found.

The other half of these tests is refusal. On a solo project the per-commit
sample is thin, and a confident verdict from four turns is exactly the kind of
plausible wrongness this phase exists to prevent — so "not enough data" is a
supported answer and is asserted as one.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT))

from tests.conftest import needs_old_history  # noqa: E402
from friday_core.observability.errors import FridayError  # noqa: E402
from friday_core.observability.regression import (  # noqa: E402
    MIN_RATE_DROP,
    MIN_TURNS_PER_COMMIT,
    changed_files,
    commit_stats,
    correlate,
    detect,
)
from friday_core.observability.spans import Span, SpanStatus  # noqa: E402

_seq = [0]


def _turn(commit: str, *, failed: bool = False, outcome: str = "spoken",
          error=FridayError.TTS_001, module="friday.tts",
          component="tts") -> list[Span]:
    """One turn's spans, tagged with the commit that produced them."""
    _seq[0] += 1
    trace = f"tr_{_seq[0]}"
    now = time.time() + _seq[0] * 0.001

    turn = Span(name="voice.turn", span_id=f"sp_t{_seq[0]}", trace_id=trace,
                parent_span_id=None, start_ns=0, end_ns=1_000_000,
                status=SpanStatus.OK,
                attributes={"outcome": outcome,
                            "had_speech_text": True,
                            "audio_delivered": not failed})
    turn.ended_at = now
    turn.component = "assistant"
    spans = [turn]

    if failed:
        stage = Span(name="tts.synthesize", span_id=f"sp_s{_seq[0]}",
                     trace_id=trace, parent_span_id=turn.span_id,
                     start_ns=0, end_ns=500_000, status=SpanStatus.ERROR,
                     error=error, error_detail="induced")
        stage.ended_at = now
        stage.module, stage.component = module, component
        spans.append(stage)

    # git_commit is read via to_dict(), which resolves it from the build info
    # cache — patch the instance so each turn can claim a different commit.
    for span in spans:
        original = span.to_dict
        span.to_dict = (lambda o=original, c=commit: {**o(), "git_commit": c})
    return spans


def _history(good_commit: str, bad_commit: str, good_n=10, bad_n=10,
             bad_failures=9) -> list[Span]:
    spans: list[Span] = []
    for _ in range(good_n):
        spans += _turn(good_commit)
    for i in range(bad_n):
        spans += _turn(bad_commit, failed=i < bad_failures)
    return spans


# ── THE acceptance test, against real history ───────────────────────────────

def test_a_known_bad_commit_range_identifies_the_introducing_commit():
    """c908dea is the real commit that introduced the silent-turn regression."""
    good = "c908dea~1"
    bad = "c908dea"

    report = detect(_history(good, bad), repo=ROOT, order=[good, bad])

    assert report.detected is True
    assert report.first_bad.commit == bad
    assert report.last_good.commit == good


@needs_old_history
def test_it_names_the_changed_file_that_is_on_the_failing_path():
    """c908dea touched backend/friday/tts.py and a test file. The failing
    spans are TTS spans, so tts.py is what to read first."""
    report = detect(_history("c908dea~1", "c908dea"), repo=ROOT,
                    order=["c908dea~1", "c908dea"])

    assert "backend/friday/tts.py" in report.correlated_files


@needs_old_history
def test_test_files_are_excluded_from_the_suspects():
    """They change constantly and are almost never what broke production —
    leaving them in buries the one file worth reading."""
    files = changed_files("c908dea~1", "c908dea", repo=ROOT)

    assert "backend/friday/tts.py" in files
    assert not [f for f in files if f.startswith("tests/")]


@needs_old_history
def test_the_summary_reads_like_a_bug_report():
    report = detect(_history("c908dea~1", "c908dea"), repo=ROOT,
                    order=["c908dea~1", "c908dea"])
    text = report.summary()

    assert "Regression began between" in text
    assert "100%" in text and "10%" in text
    assert "backend/friday/tts.py" in text
    assert "TTS-001" in text


# ── refusal when the data is thin ───────────────────────────────────────────

def test_it_refuses_to_name_a_culprit_from_too_few_turns():
    """A confident verdict from four turns is exactly the plausible wrongness
    this phase exists to prevent."""
    spans = _turn("aaa") + _turn("aaa") + _turn("bbb", failed=True) \
        + _turn("bbb", failed=True)

    report = detect(spans)

    assert report.detected is False
    assert "need 5+ turns" in report.reason


def test_the_refusal_says_what_data_it_actually_has():
    """So the answer is "collect more", not "it is broken somehow"."""
    spans = []
    for _ in range(3):
        spans += _turn("aaa")

    report = detect(spans)

    assert "aaa=3" in report.reason


def test_no_turns_at_all_is_reported_plainly():
    assert "no turns" in detect([]).reason


def test_a_single_commit_cannot_be_compared_against_anything():
    spans = []
    for _ in range(20):
        spans += _turn("only-one")

    assert detect(spans).detected is False


def test_a_small_dip_is_not_called_a_regression():
    """Variance is not a bug. One failure in ten is noise at this volume."""
    spans = _history("good", "bad", good_n=10, bad_n=10, bad_failures=1)

    report = detect(spans, repo=ROOT, order=["good", "bad"])

    assert report.detected is False
    assert "no drop of" in report.reason


def test_a_real_collapse_is_called_a_regression():
    spans = _history("good", "bad", good_n=10, bad_n=10, bad_failures=9)

    assert detect(spans, repo=ROOT, order=["good", "bad"]).detected is True


# ── the statistics themselves ───────────────────────────────────────────────

def test_a_turn_is_counted_once_not_once_per_stage():
    """Stage spans inherit the commit; counting them would multiply every turn
    by its number of stages and make every rate meaningless."""
    spans = _turn("abc", failed=True)          # 2 spans, 1 turn

    stats = commit_stats(spans)

    assert stats["abc"].total == 1
    assert stats["abc"].failed == 1


def test_unaddressed_turns_do_not_count_against_the_build():
    """An echo or a dropped wake word is not a fault of the commit."""
    spans = []
    for _ in range(5):
        spans += _turn("abc", outcome="ignored")

    stats = commit_stats(spans)

    assert stats["abc"].total == 5
    assert stats["abc"].failed == 0
    assert stats["abc"].success_rate == 1.0


def test_the_dominant_failure_is_reported():
    spans = []
    for _ in range(6):
        spans += _turn("abc", failed=True, error=FridayError.TTS_001)
    spans += _turn("abc", failed=True, error=FridayError.OUT_003)

    assert commit_stats(spans)["abc"].top_failure == "TTS-001"


def test_success_rate_is_computed_from_addressed_turns():
    spans = _history("x", "y", good_n=10, bad_n=10, bad_failures=5)

    stats = commit_stats(spans)

    assert stats["x"].success_rate == 1.0
    assert stats["y"].success_rate == pytest.approx(0.5)


def test_commits_are_ordered_by_when_their_turns_were_seen():
    """Without an explicit order, recorded traces are the only evidence of
    sequence available."""
    spans = _history("older", "newer", good_n=6, bad_n=6, bad_failures=6)

    report = detect(spans, repo=ROOT)

    assert report.detected is True
    assert report.first_bad.commit == "newer"


# ── correlation is a hint, not a verdict ────────────────────────────────────

def test_correlation_matches_the_failing_component():
    failing = _turn("c", failed=True, module="friday.tts", component="tts")[1:]

    hits = correlate(["backend/friday/tts.py", "backend/friday/memory.py"], failing)

    assert hits == ["backend/friday/tts.py"]


def test_correlation_returns_nothing_rather_than_guessing():
    """When no changed file is on the failing path, saying so beats picking
    one at random."""
    failing = _turn("c", failed=True, module="friday.tts", component="tts")[1:]

    assert correlate(["docs/readme.md", "infra/compose.yml"], failing) == []


def test_uncorrelated_changes_are_still_listed_as_context():
    report = detect(_history("c908dea~1", "c908dea"), repo=ROOT,
                    order=["c908dea~1", "c908dea"])

    assert set(report.correlated_files) <= set(report.changed_files)


def test_a_missing_git_repo_degrades_rather_than_raising():
    report = detect(_history("nope-a", "nope-b"), repo=Path("/nonexistent"),
                    order=["nope-a", "nope-b"])

    assert report.detected is True          # the rate drop is still real
    assert report.changed_files == []       # git just could not help


# ── thresholds are stated, not buried ───────────────────────────────────────

def test_the_thresholds_are_honest_about_being_conservative():
    assert MIN_TURNS_PER_COMMIT >= 5
    assert MIN_RATE_DROP >= 0.2
