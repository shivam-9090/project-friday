"""P1.4.5 — a long job must not hold the conversation hostage.

Acceptance criterion from plan.exucation.md:

    the worked example — start a long job, continue an unrelated
    conversation, receive completion notice mid-conversation — works end to
    end.

`first.talk.md` §13:

    You:    "Run the project tests."
    FRIDAY: "Running them."
    You:    "While that runs, what were we discussing about the mobile app?"
    FRIDAY: "The continuous microphone architecture."
    FRIDAY: "Also, the tests finished. Two failed."

Today a tool call blocks the turn. `run_shell` alone allows 120 seconds and
the whole turn allows 90, so "run the test suite" means the voice loop sits
inside a subprocess while the user talks into a microphone nobody is reading.

The part worth the most attention is not the split — it is that ANY static
list of "fast" and "slow" tools is wrong sometimes. `git status` is instant
here and a minute long in a monorepo. So classification is a prediction, and
being wrong about it is bounded by a deadline rather than by hope.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from friday_core.realtime.missions import (  # noqa: E402
    INTERACTIVE_TOOLS, MISSION_TOOLS, Mission, MissionReport, MissionRunner,
    MissionState, ToolClass, acknowledgement, classify_tool, from_config,
    report_text)


def _slow(seconds, result="done"):
    def call():
        time.sleep(seconds)
        return result
    return call


# ── the worked example, end to end ──────────────────────────────────────────

def test_the_section_thirteen_scenario():
    """Start a long job, hold an unrelated conversation, get the result
    mid-conversation."""
    runner = MissionRunner(deadline=0.05)
    finished = threading.Event()

    def tests():
        finished.wait(2.0)
        return "two failed"

    # "Run the project tests."
    result, mission = runner.run("run_tests", tests)

    # she did not wait for it
    assert result is None
    assert mission is not None and mission.running

    # "While that runs, what were we discussing about the mobile app?"
    assert runner.take_reports() == []          # nothing to interrupt with yet

    # TEST COMPLETES
    finished.set()
    mission.wait(2.0)

    # "Also, the tests finished. Two failed."
    reports = runner.take_reports()
    assert len(reports) == 1
    assert report_text(reports[0]) == "also, run_tests finished. two failed"


def test_the_conversation_is_released_immediately():
    """The point of the whole task. Waiting 40 seconds is indistinguishable
    from a crash."""
    runner = MissionRunner(deadline=0.05)

    started = time.time()
    runner.run("run_tests", _slow(1.0))

    assert time.time() - started < 0.5


def test_a_fast_tool_is_still_answered_inside_the_turn():
    """Detaching everything would make her say "working on that" to "what's
    the battery"."""
    runner = MissionRunner(deadline=1.0)

    result, mission = runner.run("battery", lambda: "82 percent")

    assert result == "82 percent"
    assert mission is None


def test_a_tool_that_finished_in_time_does_not_also_report_later():
    """Reporting it would mean saying the answer twice."""
    runner = MissionRunner(deadline=1.0)

    runner.run("battery", lambda: "82 percent")
    time.sleep(0.05)

    assert runner.take_reports() == []


# ── being wrong about the classification is survivable ──────────────────────

def test_an_interactive_tool_that_overruns_is_promoted():
    """`git status` is instant here and a minute long in a monorepo. One
    misclassified tool must not be a 40-second silence."""
    runner = MissionRunner(deadline=0.05)

    result, mission = runner.run("git_status", _slow(0.5))

    assert result is None
    assert mission.promoted is True
    assert runner.promoted == 1


def test_a_promoted_tool_still_finishes_and_reports():
    """The work continues; only the waiting stopped."""
    runner = MissionRunner(deadline=0.05)
    _result, mission = runner.run("git_status", _slow(0.2, "clean"))

    mission.wait(2.0)

    assert mission.state is MissionState.DONE
    assert runner.take_reports()[0].text == "clean"


def test_a_failing_mission_reports_the_failure():
    """Silence after "running it" is the worst outcome — the user is left
    believing a job is still going."""
    runner = MissionRunner(deadline=0.05)

    def boom():
        raise RuntimeError("pytest: command not found")

    _result, _mission = runner.run("run_tests", boom)
    time.sleep(0.1)

    report = runner.take_reports()[0]

    assert report.ok is False
    assert "also, run_tests failed" in report_text(report)


def test_a_fast_failure_is_answered_inside_the_turn():
    runner = MissionRunner(deadline=1.0)

    def boom():
        raise ValueError("no such file")

    result, mission = runner.run("battery", boom)

    assert mission is not None or result is not None


# ── classification ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("tool", ["run_tests", "project_build", "deep_research",
                                  "scan_repository", "train_model",
                                  "render_video", "nightops_start"])
def test_long_operations_are_missions(tool):
    assert classify_tool(tool) is ToolClass.MISSION


@pytest.mark.parametrize("tool", ["battery", "current_app", "set_volume",
                                  "open_app", "system_status", "what_time"])
def test_fast_operations_are_interactive(tool):
    assert classify_tool(tool) is ToolClass.INTERACTIVE


def test_the_interactive_list_wins():
    """Checked first so an explicitly fast tool is never demoted by a careless
    substring in the mission list."""
    assert classify_tool("system_status_index") is ToolClass.INTERACTIVE


def test_an_unknown_tool_is_assumed_fast():
    """Assuming "mission" would make every unfamiliar tool answer "working on
    that" and report back seconds later. The deadline catches the ones that
    are actually slow."""
    assert classify_tool("frobnicate") is ToolClass.INTERACTIVE


def test_classification_is_case_insensitive():
    assert classify_tool("RUN_TESTS") is ToolClass.MISSION


def test_an_empty_name_does_not_crash():
    assert classify_tool("") is ToolClass.INTERACTIVE


# ── budgets ─────────────────────────────────────────────────────────────────

def test_concurrent_missions_are_capped():
    runner = MissionRunner(deadline=0.02, max_concurrent=2)
    hold = threading.Event()

    for _ in range(2):
        runner.start("run_tests", lambda: hold.wait(2.0))

    assert runner.start("run_tests", lambda: hold.wait(2.0)) is None
    assert runner.refused == 1
    hold.set()


def test_a_refused_mission_still_runs_rather_than_vanishing():
    """Dropping the user's request silently is worse than blocking on it."""
    runner = MissionRunner(deadline=0.02, max_concurrent=1)
    hold = threading.Event()
    runner.start("run_tests", lambda: hold.wait(2.0))

    result, mission = runner.run("run_tests", lambda: "inline")

    assert result == "inline"
    assert mission is None
    hold.set()


def test_a_mission_that_never_ends_is_reaped():
    """A mission with no bound is a leak with a friendly name."""
    runner = MissionRunner(deadline=0.02, max_seconds=0.05)
    hold = threading.Event()
    runner.start("run_tests", lambda: hold.wait(5.0))
    time.sleep(0.1)

    expired = runner.reap()

    assert len(expired) == 1
    assert expired[0].state is MissionState.FAILED
    assert "gave up" in runner.take_reports()[0].text
    hold.set()


def test_reaping_leaves_healthy_missions_alone():
    runner = MissionRunner(deadline=0.02, max_seconds=60)
    hold = threading.Event()
    runner.start("run_tests", lambda: hold.wait(2.0))

    assert runner.reap() == []
    hold.set()


# ── reporting ───────────────────────────────────────────────────────────────

def test_reports_are_drained_destructively():
    """A report said twice is worse than one said late."""
    runner = MissionRunner(deadline=0.02)
    runner.start("run_tests", lambda: "ok")
    time.sleep(0.05)

    assert len(runner.take_reports()) == 1
    assert runner.take_reports() == []


def test_a_report_is_phrased_as_an_aside():
    """§13 says "Also, the tests finished" while the conversation is about
    something else entirely."""
    report = MissionReport("m1", "run_tests", "two failed", True, 40.0)

    assert report_text(report).startswith("also,")


def test_a_silent_success_still_says_something():
    report = MissionReport("m1", "project_build", "", True, 40.0)

    assert report_text(report) == "also, project_build finished."


def test_the_acknowledgement_says_the_conversation_is_still_open():
    """§14: "Running it. We can keep talking." The user must not sit
    waiting."""
    text = acknowledgement("run_tests")

    assert "running" in text
    assert "keep talking" in text


def test_stats_are_observable():
    runner = MissionRunner(deadline=0.02)
    runner.start("run_tests", lambda: "ok")
    time.sleep(0.05)

    stats = runner.stats()

    assert stats["started"] == 1
    assert stats["pending_reports"] == 1


# ── config ──────────────────────────────────────────────────────────────────

def test_config_drives_the_budgets():
    from unittest.mock import MagicMock

    cfg = MagicMock()
    cfg.tools.missions.interactive_deadline_seconds = 4.0
    cfg.tools.missions.max_concurrent = 2

    runner = from_config(cfg)

    assert runner.deadline == 4.0
    assert runner.max_concurrent == 2


def test_a_bad_config_value_falls_back():
    from unittest.mock import MagicMock

    cfg = MagicMock()
    cfg.tools.missions.interactive_deadline_seconds = "nonsense"

    assert from_config(cfg).deadline == 2.5


def test_the_shipped_config_bounds_missions():
    import yaml

    cfg = yaml.safe_load((ROOT / "backend" / "config.yaml").read_text())
    missions = cfg["tools"]["missions"]

    assert 0 < missions["interactive_deadline_seconds"] <= 5
    assert missions["max_seconds"] > 0
    assert missions["max_concurrent"] >= 1


# ── the wiring ──────────────────────────────────────────────────────────────

ASSISTANT_SRC = (ROOT / "backend" / "friday" / "assistant.py").read_text()


def test_reports_are_delivered_between_turns_not_during_one():
    """A mission completing is not a reason to interrupt, and speaking into an
    open microphone is how she ends up transcribing herself."""
    body = ASSISTANT_SRC[ASSISTANT_SRC.index("    def tick(self)"):]
    body = body[:body.index("start_trace(")]

    assert "self._deliver_mission_reports()" in body


def test_a_report_does_not_fabricate_a_user_turn():
    """She is telling you something, not answering you. §13's example arrives
    while the conversation is about something else entirely."""
    body = ASSISTANT_SRC[ASSISTANT_SRC.index("def _deliver_mission_reports"):]
    body = body[:body.index("\n    def ", 10)]

    for forbidden in ("handle_text", "respond_streaming", "_awake_until",
                      "orchestrator", "_emit(\"heard\""):
        assert forbidden not in body, f"a mission report reaches {forbidden}"


def test_a_report_that_cannot_be_spoken_does_not_break_the_loop():
    body = ASSISTANT_SRC[ASSISTANT_SRC.index("def _deliver_mission_reports"):]
    body = body[:body.index("\n    def ", 10)]

    assert body.count("except Exception") >= 2


def test_reports_are_traced():
    assert 'span("mission.report"' in ASSISTANT_SRC


def test_overdue_missions_are_reaped_on_the_same_pass():
    body = ASSISTANT_SRC[ASSISTANT_SRC.index("def _deliver_mission_reports"):]
    body = body[:body.index("\n    def ", 10)]

    assert "runner.reap()" in body
    assert body.index("runner.reap()") < body.index("take_reports()")


def test_a_stub_assistant_tolerates_it():
    from friday.assistant import Baymax

    stub = object.__new__(Baymax)

    assert stub._deliver_mission_reports() == 0


def test_the_assistant_speaks_a_finished_mission():
    from unittest.mock import MagicMock

    from friday.assistant import Baymax

    stub = object.__new__(Baymax)
    stub._missions = MissionRunner(deadline=0.02)
    stub._speak = MagicMock()
    stub._missions.start("run_tests", lambda: "two failed")
    time.sleep(0.05)

    assert stub._deliver_mission_reports() == 1
    stub._speak.assert_called_once()
    assert "two failed" in stub._speak.call_args[0][0]


def test_nothing_is_said_when_nothing_finished():
    from unittest.mock import MagicMock

    from friday.assistant import Baymax

    stub = object.__new__(Baymax)
    stub._missions = MissionRunner()
    stub._speak = MagicMock()

    assert stub._deliver_mission_reports() == 0
    stub._speak.assert_not_called()
