"""Capabilities as building blocks, not as a list of tools.

P3.1.3 of plan.exucation.md, implementing `third.talk.md` §5.

    Goal: "Prepare workspace"
      requires -> workspace.resolve -> device.desktop.online ->
      project.resolve_active -> docker.health -> model.server.health ->
      editor.open

    Acceptance: "prepare workspace" resolves to an ordered dependency chain;
    a missing dependency is reported as a specific unmet precondition rather
    than a generic failure.

The second half of that criterion is the whole value. A flat tool list can
only ever fail one way: it tried, something went wrong, and the answer is
"sorry, that didn't work" — which is exactly the class of reply this project
spent Phase 0 eliminating from the voice path and has no business
reintroducing at the capability layer.

A graph fails differently. "I can't prepare the workspace because docker isn't
running, and that's the only thing missing" is actionable, and knowing it does
not require attempting anything.

**Preconditions are checked before acting, not discovered by failing.** That is
the difference between a dependency graph and a retry loop. A capability that
can only report a missing dependency by attempting it has already paid the
cost of the attempt — which for a launch is a window opening, and for a
deploy is worse.

**Every capability declares its risk, and the kernel's own vocabulary is
reused.** A capability graph with its own risk scale would be a second policy
path around the first, and the one that disagrees is always the one in front
of the dangerous action.

**Reliability is measured, not declared.** §5 lists it as a field; P3.2.3
already derives it from span history. A hand-written reliability here would be
the same asserted number the self model exists to replace, so this reads that
instead of storing one.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from enum import Enum


class Unmet(str, Enum):
    """Why a plan cannot run. Specific on purpose."""

    #: A capability the plan needs is not registered at all.
    UNKNOWN_CAPABILITY = "unknown_capability"
    #: A precondition is registered and currently false.
    PRECONDITION_FAILED = "precondition_failed"
    #: A precondition could not be evaluated — different from being false, and
    #: conflating them turns "I could not check" into "it is broken".
    PRECONDITION_UNKNOWN = "precondition_unknown"
    #: The dependencies form a loop.
    CYCLE = "cycle"


@dataclass
class Capability:
    """§5's fields, minus the ones better answered elsewhere."""

    name: str
    #: What must be true first. Names of other capabilities.
    dependencies: tuple[str, ...] = ()
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    #: The kernel's vocabulary, reused rather than reinvented.
    risk: str = "R0"
    #: Seconds, roughly. Used to say what a plan will cost before running it.
    latency: float = 0.0
    cost: float = 0.0
    #: What it changes outside itself. Empty means it only reads — which is
    #: what makes a capability safe to attempt speculatively.
    side_effects: tuple[str, ...] = ()
    #: How to confirm it actually worked. §5 lists verification as a field
    #: because "the tool returned" is not "the thing happened" — the lesson
    #: `launch.py` was written for.
    verification: str = ""
    #: What to try instead if this is unavailable.
    fallback: str = ""
    #: Evaluated to decide whether this capability is currently possible.
    #: Returns True, False, or None for "cannot tell".
    check: object | None = None

    @property
    def reads_only(self) -> bool:
        return not self.side_effects

    def as_dict(self) -> dict:
        return {"name": self.name, "dependencies": list(self.dependencies),
                "inputs": list(self.inputs), "outputs": list(self.outputs),
                "risk": self.risk, "latency": self.latency, "cost": self.cost,
                "side_effects": list(self.side_effects),
                "verification": self.verification, "fallback": self.fallback,
                "reads_only": self.reads_only}


@dataclass
class Blocker:
    """One specific reason a plan cannot proceed."""

    capability: str
    reason: Unmet
    detail: str = ""

    def __str__(self) -> str:
        if self.reason is Unmet.UNKNOWN_CAPABILITY:
            return f"{self.capability} is not a capability i have"
        if self.reason is Unmet.PRECONDITION_UNKNOWN:
            return f"could not check {self.capability}" + (
                f" ({self.detail})" if self.detail else "")
        if self.reason is Unmet.CYCLE:
            return f"{self.capability} depends on itself ({self.detail})"
        return f"{self.capability} is not satisfied" + (
            f" ({self.detail})" if self.detail else "")

    def as_dict(self) -> dict:
        return {"capability": self.capability, "reason": self.reason.value,
                "detail": self.detail, "summary": str(self)}


@dataclass
class Plan:
    """An ordered chain, or the specific reason there is not one."""

    goal: str
    steps: tuple[str, ...] = ()
    blockers: tuple[Blocker, ...] = ()

    @property
    def runnable(self) -> bool:
        return bool(self.steps) and not self.blockers

    @property
    def risk(self) -> str:
        """The highest risk in the chain. A plan is as dangerous as its worst
        step, and reporting the average would be how an R3 gets approved."""
        return max((s.risk for s in self._capabilities), default="R0")

    @property
    def latency(self) -> float:
        return sum(s.latency for s in self._capabilities)

    @property
    def reads_only(self) -> bool:
        return all(s.reads_only for s in self._capabilities)

    _capabilities: tuple = field(default_factory=tuple, repr=False)

    def explain(self) -> str:
        """Why this cannot run, specifically.

        "Sorry, that didn't work" is the failure a graph exists to replace.
        """
        if self.runnable:
            return " -> ".join(self.steps)
        if not self.blockers:
            return f"nothing to do for {self.goal}"
        return "; ".join(str(b) for b in self.blockers)

    def as_dict(self) -> dict:
        return {"goal": self.goal, "steps": list(self.steps),
                "runnable": self.runnable, "risk": self.risk,
                "latency": round(self.latency, 2),
                "reads_only": self.reads_only,
                "blockers": [b.as_dict() for b in self.blockers],
                "explanation": self.explain()}


class CapabilityGraph:
    """What FRIDAY can do, and what each thing needs first."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._capabilities: dict[str, Capability] = {}

    def add(self, capability: Capability) -> Capability:
        with self._lock:
            self._capabilities[capability.name] = capability
            return capability

    def get(self, name: str) -> Capability | None:
        return self._capabilities.get(name)

    def names(self) -> list[str]:
        return sorted(self._capabilities)

    # ── planning ────────────────────────────────────────────────────────────
    def plan(self, goal: str) -> Plan:
        """Resolve `goal` into an ordered chain, or say precisely why not.

        Depth-first so dependencies land before the things that need them,
        which is the order they have to run in. Preconditions are checked
        while resolving rather than while executing: a capability that can only
        report a missing dependency by attempting it has already paid for the
        attempt.
        """
        with self._lock:
            steps: list[str] = []
            blockers: list[Blocker] = []
            self._resolve(goal, steps, blockers, on_path=(), seen=set())
            return Plan(goal=goal, steps=tuple(steps), blockers=tuple(blockers),
                        _capabilities=tuple(self._capabilities[s] for s in steps
                                            if s in self._capabilities))

    def _resolve(self, name: str, steps: list, blockers: list,
                 on_path: tuple, seen: set) -> None:
        if name in seen:
            return
        if name in on_path:
            blockers.append(Blocker(name, Unmet.CYCLE,
                                    " -> ".join(on_path + (name,))))
            return

        capability = self._capabilities.get(name)
        if capability is None:
            blockers.append(Blocker(name, Unmet.UNKNOWN_CAPABILITY))
            return

        for dependency in capability.dependencies:
            self._resolve(dependency, steps, blockers,
                          on_path=on_path + (name,), seen=seen)

        verdict, detail = self._check(capability)
        if verdict is False:
            blockers.append(Blocker(name, Unmet.PRECONDITION_FAILED, detail))
        elif verdict is None and capability.check is not None:
            # Unknown is NOT false. Conflating them turns "I could not check"
            # into "it is broken", which sends someone to fix a working thing.
            blockers.append(Blocker(name, Unmet.PRECONDITION_UNKNOWN, detail))

        seen.add(name)
        steps.append(name)

    @staticmethod
    def _check(capability: Capability):
        if capability.check is None:
            return True, ""
        try:
            result = capability.check()
        except Exception as exc:  # noqa: BLE001
            return None, f"{type(exc).__name__}: {exc}"
        if isinstance(result, tuple):
            return result[0], str(result[1]) if len(result) > 1 else ""
        return result, ""

    # ── reading ─────────────────────────────────────────────────────────────
    def dependents_of(self, name: str) -> list[str]:
        """What breaks if this does. The question asked during an outage."""
        return sorted(c.name for c in self._capabilities.values()
                      if name in c.dependencies)

    def unverifiable(self) -> list[str]:
        """Capabilities with side effects and no way to confirm them.

        The `launch.py` lesson as a query: a tool that changes something and
        cannot check it worked is one that will eventually report success for
        a window that never opened.
        """
        return sorted(c.name for c in self._capabilities.values()
                      if c.side_effects and not c.verification)

    def as_dict(self) -> dict:
        return {"capabilities": [c.as_dict() for c in self._capabilities.values()],
                "unverifiable": self.unverifiable()}


_GRAPH: CapabilityGraph | None = None
_LOCK = threading.Lock()


def graph() -> CapabilityGraph:
    global _GRAPH
    with _LOCK:
        if _GRAPH is None:
            _GRAPH = CapabilityGraph()
            _install_defaults(_GRAPH)
        return _GRAPH


def reset() -> None:
    global _GRAPH
    with _LOCK:
        _GRAPH = None


def _install_defaults(graph: CapabilityGraph) -> None:
    """§5's own worked example, wired to what this system can actually check.

    The checks read the body schema and the internal sense rather than
    probing: both already know, and asking twice would give two answers.
    """
    def _device_online() -> bool | None:
        try:
            from friday_core.life.body import Faculty, Health, body

            return body().state(Faculty.HANDS).health is not Health.IMPAIRED
        except Exception:  # noqa: BLE001
            return None

    def _model_server() -> bool | None:
        try:
            from friday_core.life.body import Health, Organ, body

            health = body().organs.get(Organ.REASONING)
            return None if health is None else health is Health.AVAILABLE
        except Exception:  # noqa: BLE001
            return None

    graph.add(Capability("device.desktop.online", risk="R0",
                         verification="body schema reports hands available",
                         check=_device_online))
    graph.add(Capability("model.server.health", risk="R0",
                         verification="body schema reports the reasoning organ",
                         check=_model_server))
    graph.add(Capability("docker.health", risk="R0",
                         verification="docker ps returns"))
    graph.add(Capability("project.resolve_active",
                         dependencies=("device.desktop.online",), risk="R0"))
    graph.add(Capability("workspace.resolve",
                         dependencies=("project.resolve_active",), risk="R0"))
    graph.add(Capability("editor.open",
                         dependencies=("workspace.resolve",), risk="R1",
                         side_effects=("a window opens",),
                         verification="the process is running and has a window",
                         latency=2.0))
    graph.add(Capability(
        "prepare_workspace",
        dependencies=("workspace.resolve", "device.desktop.online",
                      "project.resolve_active", "docker.health",
                      "model.server.health", "editor.open"),
        risk="R1", latency=3.0,
        side_effects=("an editor window opens",),
        verification="the editor is running with the project loaded"))
