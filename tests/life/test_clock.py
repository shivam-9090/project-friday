"""P3.3.1 — duration, not the time of day.

Acceptance criterion from plan.exucation.md:

    a Docker build running 19 minutes against a 4-6 minute baseline is flagged
    as abnormal with no LLM call.

`4th-talk.md` §12:

    Docker build normally 4-6 minutes. Current build: 19 minutes. Something
    abnormal. **No LLM required.**

"No LLM required" is not an optimisation note, it is the design. Asking a
model whether nineteen minutes is a long time for a docker build gets an
answer that sounds right and is grounded in nothing — the model has never seen
this machine's builds. The baseline is in the history, the comparison is
arithmetic, and paying a model call for it buys a chance to be wrong.
"""
from __future__ import annotations

import ast
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from friday_core.life.clock import (  # noqa: E402
    MIN_HISTORY, Baseline, Clock, Unusual, _duration)

MINUTE = 60.0


def _built(clock, *minutes):
    for m in minutes:
        clock.record("docker build", m * MINUTE)
    return clock


# ── the acceptance criterion ────────────────────────────────────────────────

def test_a_nineteen_minute_build_against_a_four_to_six_minute_baseline():
    """§12's example, verbatim."""
    clock = _built(Clock(), 4, 5, 6, 4.5, 5.5, 5, 4.8)

    verdict = clock.judge("docker build", 19 * MINUTE)

    assert verdict.verdict is Unusual.SLOW
    assert verdict.abnormal is True
    assert "much longer than usual" in verdict.describe()


def test_the_baseline_is_the_four_to_six_minutes_it_should_be():
    clock = _built(Clock(), 4, 5, 6, 4.5, 5.5, 5, 4.8)

    assert clock.baseline("docker build").describe() == (
        "docker build: normally 4m-6m (median 5m, 7 runs)")


def test_no_model_is_involved():
    """Asking a model whether nineteen minutes is long gets an answer that
    sounds right and is grounded in nothing — it has never seen this machine's
    builds."""
    source = (ROOT / "friday_core" / "life" / "clock.py").read_text()
    names = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)

    for forbidden in ("respond", "simple_chat", "chat", "generate", "brain",
                      "requests"):
        assert forbidden not in names


def test_a_normal_build_is_not_flagged():
    """A detector that fires on everything is one people turn off."""
    clock = _built(Clock(), 4, 5, 6, 4.5, 5.5, 5, 4.8)

    assert clock.judge("docker build", 5 * MINUTE).abnormal is False


# ── noticing before it finishes ─────────────────────────────────────────────

def test_something_still_running_can_already_be_abnormal():
    """§12's example is a build that has NOT ended. Waiting for it to finish
    before noticing is noticing far too late — the value is knowing at minute
    nineteen rather than at minute forty."""
    clock = _built(Clock(), 4, 5, 6, 4.5, 5.5, 5, 4.8)
    ongoing = clock.start("docker build", label="mobile-voice")
    ongoing.started_at -= 19 * MINUTE

    overrunning = clock.overrunning()

    assert len(overrunning) == 1
    assert overrunning[0].verdict is Unusual.SLOW


def test_something_running_normally_is_not_reported():
    clock = _built(Clock(), 4, 5, 6, 4.5, 5.5, 5, 4.8)
    ongoing = clock.start("docker build")
    ongoing.started_at -= 2 * MINUTE

    assert clock.overrunning() == []


def test_finishing_records_the_duration_and_judges_it():
    clock = _built(Clock(), 4, 5, 6, 4.5, 5.5, 5, 4.8)
    ongoing = clock.start("docker build")
    ongoing.started_at -= 19 * MINUTE

    verdict = clock.finish(ongoing.id)

    assert verdict.verdict is Unusual.SLOW
    assert clock.running() == []


def test_finishing_something_unknown_is_not_an_error():
    assert Clock().finish("dur_nope") is None


# ── abnormal is not the same as bad ─────────────────────────────────────────

def test_a_suspiciously_fast_run_is_also_unusual():
    """A cache that silently stopped working looks exactly like a fast build,
    and a detector that only looks for slowness never sees it."""
    clock = _built(Clock(), 4, 5, 6, 4.5, 5.5, 5, 4.8)

    verdict = clock.judge("docker build", 40)

    assert verdict.verdict is Unusual.FAST
    assert verdict.abnormal is True
    assert "much faster than usual" in verdict.describe()


def test_only_slowness_counts_as_overrunning():
    """Something still running cannot be too fast."""
    clock = _built(Clock(), 4, 5, 6, 4.5, 5.5, 5, 4.8)
    clock.start("docker build")

    assert clock.overrunning() == []


# ── a baseline needs enough history ─────────────────────────────────────────

def test_two_runs_do_not_establish_a_baseline():
    """Flagging the third run as abnormal because it took six minutes is how a
    system trains people to ignore it."""
    clock = _built(Clock(), 4, 5)

    verdict = clock.judge("docker build", 19 * MINUTE)

    assert verdict.verdict is Unusual.NO_BASELINE
    assert verdict.abnormal is False
    assert "no baseline to compare against yet" in verdict.describe()


def test_the_minimum_is_reachable_in_a_day():
    assert MIN_HISTORY == 5


def test_a_baseline_with_no_history_says_so():
    assert "no baseline yet" in Clock().baseline("docker build").describe()


def test_the_run_being_judged_is_not_in_the_history_it_is_judged_against():
    """A run added before the comparison is a run partly measuring itself."""
    clock = _built(Clock(), 4, 5, 6, 4.5, 5.5, 5, 4.8)

    verdict = clock.record("docker build", 19 * MINUTE)

    assert verdict.baseline.samples == 7          # not 8
    assert clock.baseline("docker build").samples == 8


def test_one_outlier_in_the_history_does_not_move_the_band_at_all():
    """The property MAD was chosen for, and stronger than expected: adding a
    19-minute run to seven normal ones leaves the median and the spread
    untouched, so the next 19-minute run is just as surprising. A mean and a
    standard deviation would have absorbed it."""
    clock = _built(Clock(), 4, 5, 6, 4.5, 5.5, 5, 4.8)
    before = clock.baseline("docker build")

    clock.record("docker build", 19 * MINUTE)
    after = clock.baseline("docker build")

    assert after.median == before.median
    assert after.high == before.high


# ── one outlier must not hide the next ──────────────────────────────────────

def test_a_single_disaster_does_not_widen_the_band_enough_to_hide_a_repeat():
    """Median absolute deviation rather than standard deviation, precisely
    because a mean and an SD would absorb the outlier and stop reporting."""
    clock = _built(Clock(), 4, 5, 6, 4.5, 5.5, 5, 4.8)
    clock.record("docker build", 40 * MINUTE)

    assert clock.judge("docker build", 19 * MINUTE).verdict is Unusual.SLOW


def test_a_perfectly_consistent_thing_still_gets_a_band():
    """A MAD of zero would flag every run differing by a millisecond."""
    clock = Clock()
    for _ in range(10):
        clock.record("cron tick", 60.0)

    assert clock.judge("cron tick", 60.5).verdict is Unusual.NORMAL
    assert clock.judge("cron tick", 600.0).verdict is Unusual.SLOW


# ── what normal means changes ───────────────────────────────────────────────

def test_old_runs_stop_informing_the_baseline():
    """What "normal" means for a docker build changes when the Dockerfile
    does."""
    now = time.time()
    clock = Clock(window=3600)
    for m in (30, 30, 30, 30, 30, 30):
        clock.record("docker build", m * MINUTE, now=now - 7200)
    for m in (4, 5, 6, 4.5, 5.5, 5):
        clock.record("docker build", m * MINUTE, now=now)

    baseline = clock.baseline("docker build", now=now)

    assert baseline.samples == 6
    assert 4 * MINUTE <= baseline.median <= 6 * MINUTE


# ── promises ────────────────────────────────────────────────────────────────

def test_give_me_ten_minutes_twelve_minutes_later():
    """§12's other example."""
    now = time.time()
    said_at = now - 12 * MINUTE

    assert Clock().overdue(said_at, 10 * MINUTE, now=now) is True
    assert Clock().overdue(said_at, 20 * MINUTE, now=now) is False


def test_elapsed_since_is_available_without_a_baseline():
    now = time.time()

    assert Clock().elapsed_since(now - 90, now) == pytest.approx(90)


# ── reading it ──────────────────────────────────────────────────────────────

def test_durations_are_written_the_way_a_person_reads_them():
    assert _duration(45) == "45s"
    assert _duration(19 * MINUTE) == "19m"
    assert _duration(2.5 * 3600) == "2.5h"
    assert _duration(None) == "?"


def test_the_clock_serialises():
    clock = _built(Clock(), 4, 5, 6, 4.5, 5.5, 5, 4.8)
    ongoing = clock.start("docker build", label="mobile-voice")
    ongoing.started_at -= 19 * MINUTE

    payload = clock.as_dict()

    assert "docker build" in payload["baselines"]
    assert payload["running"][0]["label"] == "mobile-voice"
    assert payload["overrunning"][0]["verdict"] == "slow"


def test_several_kinds_are_tracked_independently():
    clock = Clock()
    for _ in range(6):
        clock.record("docker build", 5 * MINUTE)
        clock.record("test suite", 30.0)

    assert clock.judge("test suite", 5 * MINUTE).verdict is Unusual.SLOW
    assert clock.judge("docker build", 5 * MINUTE).verdict is Unusual.NORMAL


# ── the wiring ──────────────────────────────────────────────────────────────

def test_detached_missions_are_timed():
    """The mission runner is the only thing that knows a long job is in
    flight, and a build at nineteen minutes is worth noticing before it
    finishes."""
    source = (ROOT / "friday_core" / "realtime" / "missions.py").read_text()
    body = source[source.index("def _run():"):]
    body = body[:body.index("threading.Thread")]

    assert "clock().start(" in body
    assert "clock().finish(" in body


def test_a_missing_clock_does_not_break_a_mission():
    """Timing is bookkeeping alongside real work."""
    source = (ROOT / "friday_core" / "realtime" / "missions.py").read_text()
    body = source[source.index("def _run():"):]
    body = body[:body.index("threading.Thread")]

    assert body.count("except Exception") >= 2


def test_a_mission_builds_a_baseline_over_repeated_runs():
    import threading

    from friday_core.life import clock as clock_module
    from friday_core.realtime.missions import MissionRunner

    clock_module.reset()
    try:
        runner = MissionRunner(deadline=0.01)
        done = threading.Event()
        for _ in range(6):
            mission = runner.start("run_tests", lambda: "ok")
            mission.wait(2.0)
        done.set()
        time.sleep(0.05)

        baseline = clock_module.clock().baseline("mission.run_tests")
        assert baseline.samples >= 5
    finally:
        clock_module.reset()
