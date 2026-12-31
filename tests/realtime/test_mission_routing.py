"""P1.4.5, live — every tool call now goes through the mission runner.

The runner and the report path shipped first; the registry still called tools
inline, so the split was available and tested but did nothing. That is the
shape of most bugs this project has had to fix: two implementations of the
same thing, with the weaker one live.

The ordering constraint is the important one. §13's diagram is explicit:

    GPT-OSS decides tool -> Kernel authorizes -> durable async execution

Detaching BEFORE authorization would turn every confirmation prompt into a
race the user cannot win — the R2/R3 gate would still be deciding while the
work was already happening.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from friday.tools import ToolRegistry  # noqa: E402
from friday_core.realtime.missions import MissionRunner  # noqa: E402

TOOLS_SRC = (ROOT / "backend" / "friday" / "tools.py").read_text()


def _registry(runner=None) -> ToolRegistry:
    registry = object.__new__(ToolRegistry)
    registry.missions = runner
    return registry


# ── authorization happens first ─────────────────────────────────────────────

def test_the_risk_gate_runs_before_anything_detaches():
    """Detaching first would turn every confirmation prompt into a race the
    user cannot win."""
    body = TOOLS_SRC[TOOLS_SRC.index("    def call(self, name: str"):]

    assert body.index("self.get_risk_level(name)") < body.index("_run_maybe_detached")
    assert body.index("REQUIRES_CONFIRMATION") < body.index("_run_maybe_detached")


def test_the_audit_log_still_records_the_call():
    body = TOOLS_SRC[TOOLS_SRC.index("    def call(self, name: str"):]

    assert body.index("_run_maybe_detached") < body.index('"risk_level": risk')


# ── routing ─────────────────────────────────────────────────────────────────

def test_a_fast_tool_is_answered_inside_the_turn():
    registry = _registry(MissionRunner(deadline=1.0))

    assert registry._run_maybe_detached("battery", lambda: "82 percent") == "82 percent"


def test_a_long_tool_returns_an_acknowledgement_instead_of_blocking():
    """§14: "Running it. We can keep talking." The model sees this, so it says
    that rather than narrating a wait which is not happening."""
    registry = _registry(MissionRunner(deadline=0.05))
    hold = threading.Event()

    result = registry._run_maybe_detached("run_tests", lambda: hold.wait(2.0))

    assert "keep talking" in result
    hold.set()


def test_the_real_result_arrives_through_the_report_queue():
    runner = MissionRunner(deadline=0.05)
    registry = _registry(runner)

    def tests():
        time.sleep(0.15)             # slower than the deadline, so it detaches
        return "two failed"

    assert "keep talking" in registry._run_maybe_detached("run_tests", tests)
    time.sleep(0.3)

    reports = runner.take_reports()
    assert len(reports) == 1
    assert reports[0].text == "two failed"


def test_a_predicted_mission_that_is_actually_fast_is_still_answered_inline():
    """A "mission" that finishes in 300ms reported back as an aside would be
    strange — she would say "running it" and then immediately "also, it
    finished"."""
    registry = _registry(MissionRunner(deadline=2.5))

    result = registry._run_maybe_detached("run_tests", lambda: "all green")

    assert result == "all green"


def test_a_misclassified_slow_tool_is_promoted_rather_than_blocking():
    """The deadline is what makes being wrong about the classification
    survivable."""
    runner = MissionRunner(deadline=0.05)
    registry = _registry(runner)
    hold = threading.Event()

    result = registry._run_maybe_detached("git_status", lambda: hold.wait(2.0))

    assert "keep talking" in result
    assert runner.promoted == 1
    hold.set()


# ── it must degrade to the old behaviour ────────────────────────────────────

def test_no_runner_means_a_plain_inline_call():
    """The API process and every test harness build a registry without one. A
    tool that refuses to run because a scheduler is missing would be a far
    worse bug than a tool that blocks."""
    registry = _registry(None)

    assert registry._run_maybe_detached("run_tests", lambda: "ok") == "ok"


def test_a_registry_built_by_a_harness_still_works():
    registry = object.__new__(ToolRegistry)      # no `missions` attribute

    assert registry._run_maybe_detached("battery", lambda: "82") == "82"


# ── one runner, not two ─────────────────────────────────────────────────────

def test_the_registry_owns_the_runner():
    """Every tool call already goes through it."""
    assert "self.missions = _missions_cfg(cfg)" in TOOLS_SRC


def test_the_assistant_reads_the_registrys_runner_rather_than_making_one():
    """A second runner would sit reporting the results of missions nobody
    started — the same two-implementations failure this task exists to
    close."""
    source = (ROOT / "backend" / "friday" / "assistant.py").read_text()

    assert 'getattr(getattr(self.orchestrator, "tools", None),\n                                 "missions", None)' in source
    assert "_mission_cfg(self.cfg)" not in source


def test_a_registry_without_a_config_section_still_gets_a_runner():
    from types import SimpleNamespace

    from friday_core.realtime.missions import from_config

    assert from_config(SimpleNamespace()).deadline == 2.5
