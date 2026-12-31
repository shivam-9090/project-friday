"""P3.1.3 — capabilities as building blocks, not a list of tools.

Acceptance criterion from plan.exucation.md:

    "prepare workspace" resolves to an ordered dependency chain; a missing
    dependency is reported as a specific unmet precondition rather than a
    generic failure.

`third.talk.md` §5 gives the chain:

    Goal: "Prepare workspace"
      requires -> workspace.resolve -> device.desktop.online ->
      project.resolve_active -> docker.health -> model.server.health ->
      editor.open

The second half of the criterion is where the value is. A flat tool list can
only fail one way: it tried, something went wrong, and the answer is "sorry,
that didn't work" — which is exactly the class of reply Phase 0 spent itself
eliminating from the voice path and which has no business reappearing at the
capability layer.

A graph fails differently. "I can't prepare the workspace because docker isn't
running, and that's the only thing missing" is actionable, and knowing it does
not require attempting anything.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from friday_core.life import body as body_module  # noqa: E402
from friday_core.life import capability_graph as graph_module  # noqa: E402
from friday_core.life.body import Faculty, Health, Organ  # noqa: E402
from friday_core.life.capability_graph import (  # noqa: E402
    Capability, CapabilityGraph, Unmet)


@pytest.fixture(autouse=True)
def _clean():
    graph_module.reset()
    body_module.reset()
    yield
    graph_module.reset()
    body_module.reset()


@pytest.fixture
def working_body():
    body = body_module.body()
    body.attach(Faculty.HANDS, "office-pc")
    body.set_organ(Organ.REASONING, Health.AVAILABLE)
    return body


# ── the acceptance criterion ────────────────────────────────────────────────

def test_prepare_workspace_resolves_to_an_ordered_chain(working_body):
    plan = graph_module.graph().plan("prepare_workspace")

    assert plan.runnable is True
    assert plan.steps == ("device.desktop.online", "project.resolve_active",
                          "workspace.resolve", "docker.health",
                          "model.server.health", "editor.open",
                          "prepare_workspace")


def test_dependencies_come_before_the_things_that_need_them(working_body):
    """The order they have to run in."""
    steps = graph_module.graph().plan("prepare_workspace").steps

    assert steps.index("workspace.resolve") < steps.index("editor.open")
    assert steps.index("device.desktop.online") < steps.index("project.resolve_active")
    assert steps[-1] == "prepare_workspace"


def test_a_missing_dependency_is_named_specifically(working_body):
    """Not "sorry, that didn't work"."""
    working_body.detach(Faculty.HANDS, "office-pc")

    plan = graph_module.graph().plan("prepare_workspace")

    assert plan.runnable is False
    assert plan.explain() == "device.desktop.online is not satisfied"
    assert plan.blockers[0].reason is Unmet.PRECONDITION_FAILED


def test_an_unknown_goal_says_so_rather_than_failing_generically():
    plan = graph_module.graph().plan("make_coffee")

    assert plan.explain() == "make_coffee is not a capability i have"
    assert plan.blockers[0].reason is Unmet.UNKNOWN_CAPABILITY


def test_planning_evaluates_preconditions_but_never_runs_anything():
    """The distinction the first version of this test got wrong. Planning DOES
    evaluate checks — that is the point, cheap read-only predicates instead of
    discovering a missing dependency by failing at it. What it must never do
    is EXECUTE the capability, and the graph has no way to: there is no run
    field on a capability and no execute method on the graph, because
    execution belongs to the kernel."""
    import ast

    graph = CapabilityGraph()
    graph.add(Capability("act", side_effects=("a window opens",)))

    assert not hasattr(graph.get("act"), "run")
    assert not hasattr(graph.get("act"), "execute")

    source = (ROOT / "friday_core" / "life" / "capability_graph.py").read_text()
    methods = {n.name for n in ast.walk(ast.parse(source))
               if isinstance(n, ast.FunctionDef)}
    for forbidden in ("execute", "run", "invoke", "perform"):
        assert forbidden not in methods


def test_a_blocked_plan_stops_before_the_step_that_would_act():
    """Knowing docker is down must not require opening the editor first."""
    graph = CapabilityGraph()
    opened = []
    graph.add(Capability("docker.health", check=lambda: False))
    graph.add(Capability("editor.open", dependencies=("docker.health",),
                         side_effects=("a window opens",),
                         check=lambda: opened.append(1) or True))

    plan = graph.plan("editor.open")

    assert plan.runnable is False
    assert plan.blockers[0].capability == "docker.health"


# ── could not check is not the same as false ────────────────────────────────

def test_an_unevaluable_precondition_is_distinguished_from_a_failed_one():
    """Conflating them turns "I could not check" into "it is broken", which
    sends someone to fix a working thing."""
    graph = CapabilityGraph()
    graph.add(Capability("docker.health", check=lambda: None))

    blocker = graph.plan("docker.health").blockers[0]

    assert blocker.reason is Unmet.PRECONDITION_UNKNOWN
    assert str(blocker) == "could not check docker.health"


def test_a_check_that_raises_is_unknown_not_failed():
    graph = CapabilityGraph()
    graph.add(Capability("docker.health",
                         check=lambda: (_ for _ in ()).throw(OSError("no socket"))))

    blocker = graph.plan("docker.health").blockers[0]

    assert blocker.reason is Unmet.PRECONDITION_UNKNOWN
    assert "OSError" in blocker.detail


def test_a_check_can_explain_itself():
    graph = CapabilityGraph()
    graph.add(Capability("docker.health",
                         check=lambda: (False, "daemon is not running")))

    assert "daemon is not running" in graph.plan("docker.health").explain()


def test_a_capability_with_no_check_is_assumed_possible():
    """Most capabilities have no precondition worth checking, and requiring
    one would make the graph a wall of `lambda: True`."""
    graph = CapabilityGraph()
    graph.add(Capability("editor.open"))

    assert graph.plan("editor.open").runnable is True


# ── loops ───────────────────────────────────────────────────────────────────

def test_a_dependency_cycle_is_reported_rather_than_hung():
    graph = CapabilityGraph()
    graph.add(Capability("a", dependencies=("b",)))
    graph.add(Capability("b", dependencies=("a",)))

    plan = graph.plan("a")

    assert plan.runnable is False
    assert plan.blockers[0].reason is Unmet.CYCLE
    assert "a -> b -> a" in str(plan.blockers[0])


def test_a_diamond_is_not_a_cycle():
    """Two things needing the same dependency is ordinary, and resolving it
    twice would run it twice."""
    graph = CapabilityGraph()
    graph.add(Capability("base"))
    graph.add(Capability("left", dependencies=("base",)))
    graph.add(Capability("right", dependencies=("base",)))
    graph.add(Capability("top", dependencies=("left", "right")))

    plan = graph.plan("top")

    assert plan.runnable is True
    assert plan.steps.count("base") == 1


# ── what a plan costs before it runs ────────────────────────────────────────

def test_a_plan_is_as_dangerous_as_its_worst_step():
    """Reporting the average is how an R3 gets approved."""
    graph = CapabilityGraph()
    graph.add(Capability("safe", risk="R0"))
    graph.add(Capability("dangerous", risk="R3"))
    graph.add(Capability("goal", dependencies=("safe", "dangerous"), risk="R0"))

    assert graph.plan("goal").risk == "R3"


def test_latency_is_the_sum_of_the_chain():
    graph = CapabilityGraph()
    graph.add(Capability("a", latency=1.0))
    graph.add(Capability("b", dependencies=("a",), latency=2.0))

    assert graph.plan("b").latency == 3.0


def test_a_read_only_plan_is_identifiable(working_body):
    """What makes a plan safe to attempt speculatively."""
    graph = CapabilityGraph()
    graph.add(Capability("look"))
    graph.add(Capability("touch", side_effects=("a file changes",)))

    assert graph.plan("look").reads_only is True
    assert graph.plan("touch").reads_only is False


def test_the_default_graph_knows_preparing_a_workspace_changes_things(working_body):
    assert graph_module.graph().plan("prepare_workspace").reads_only is False


# ── the launch.py lesson, as a query ────────────────────────────────────────

def test_capabilities_that_change_things_without_a_way_to_check_are_findable():
    """A tool that changes something and cannot confirm it worked will
    eventually report success for a window that never opened — which is
    exactly why launch.py exists."""
    graph = CapabilityGraph()
    graph.add(Capability("open_app", side_effects=("a window opens",)))
    graph.add(Capability("open_app_verified", side_effects=("a window opens",),
                         verification="the process has a window"))
    graph.add(Capability("read_file"))

    assert graph.unverifiable() == ["open_app"]


def test_the_default_graph_verifies_everything_that_acts(working_body):
    assert graph_module.graph().unverifiable() == []


# ── reading the graph ───────────────────────────────────────────────────────

def test_what_breaks_if_this_does_is_answerable(working_body):
    """The question asked during an outage."""
    dependents = graph_module.graph().dependents_of("device.desktop.online")

    assert "project.resolve_active" in dependents
    assert "prepare_workspace" in dependents


def test_the_graph_serialises(working_body):
    payload = graph_module.graph().as_dict()

    assert any(c["name"] == "prepare_workspace" for c in payload["capabilities"])
    assert payload["unverifiable"] == []


def test_a_plan_serialises_with_its_explanation(working_body):
    working_body.detach(Faculty.HANDS, "office-pc")

    payload = graph_module.graph().plan("prepare_workspace").as_dict()

    assert payload["runnable"] is False
    assert payload["explanation"] == "device.desktop.online is not satisfied"
    assert payload["blockers"][0]["capability"] == "device.desktop.online"


# ── the defaults read what already knows ────────────────────────────────────

def test_the_checks_read_the_body_rather_than_probing(working_body):
    """Both the body schema and interoception already know. Asking twice would
    give two answers, and the one that disagrees is always the one in front of
    the decision."""
    source = (ROOT / "friday_core" / "life" / "capability_graph.py").read_text()
    defaults = source[source.index("def _install_defaults"):]

    assert "from friday_core.life.body import" in defaults
    assert "subprocess" not in defaults


def test_an_unknown_organ_is_unknown_not_broken():
    """Nothing has reported on the reasoning organ yet. That is not the same
    as it being down."""
    body_module.body().attach(Faculty.HANDS, "office-pc")

    plan = graph_module.graph().plan("model.server.health")

    assert plan.blockers[0].reason is Unmet.PRECONDITION_UNKNOWN


def test_reliability_is_not_stored_here():
    """§5 lists it as a field, and P3.2.3 already derives it from span
    history. A hand-written one here would be the asserted number the self
    model exists to replace."""
    assert not hasattr(Capability("x"), "reliability")
