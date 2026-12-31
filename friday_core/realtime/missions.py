"""Long jobs must not hold the conversation hostage.

P1.4.5 of plan.exucation.md, implementing `first.talk.md` §13-14.

    You:    "Run the project tests."
    FRIDAY: "Running them."
                                    TEST JOB STARTS
    You:    "While that runs, what were we discussing about the mobile app?"
    FRIDAY: "The continuous microphone architecture."
                                    TEST COMPLETES
    FRIDAY: "Also, the tests finished. Two failed."

Today a tool call is a blocking function call inside the turn. `run_shell`
alone allows 120 seconds, and the whole turn allows 90 — so asking her to run
the test suite means the voice loop sits inside a subprocess while the user
says things into a microphone nobody is reading. §14 splits tools in two:

    interactive   battery, current app, volume, open application, system
                  status, simple lookup. ~1-2 seconds. She waits.
    mission       run the test suite, research, build, scan a repository,
                  train, render, NightOps. Detach and report back.

**Any static list is wrong sometimes**, and that is the important part. `git
status` is interactive in this repo and a minute long in a monorepo;
`web_search` is usually two seconds and occasionally thirty. So classification
is a *prediction*, and being wrong about it must be bounded rather than
catastrophic: an interactive tool that overruns its deadline is PROMOTED to a
mission mid-flight. The conversation continues, the work continues, and the
result arrives later — which is exactly what would have happened had the guess
been right. Without promotion, one misclassified tool is a 40-second silence,
and 40 seconds of silence is indistinguishable from a crash.

**A mission report is not a turn.** It is something she says, not something
that was asked of her, so it must not fabricate a user message, must not
become her "last reply" for the echo filter, and must not reset the wake
window. Same discipline as the backchannel manager, for the same reason: every
existing path here would treat it as a turn.
"""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum

#: §14's mission list, as tool-name fragments. Matched as substrings because
#: the same operation appears under several names across the tool registry and
#: MCP servers (`run_tests`, `pytest_run`, `project_test`).
MISSION_TOOLS = (
    "test", "build", "compile", "research", "deep_search", "scan", "index",
    "train", "render", "nightops", "mission", "benchmark", "deploy",
    "migrate", "backup", "install", "clone", "crawl",
)

#: §14's interactive list. Checked FIRST, so `system_status` does not become a
#: mission because it contains "stat"... and more importantly so an explicitly
#: fast tool is never demoted by a careless substring above.
INTERACTIVE_TOOLS = (
    "battery", "volume", "current_app", "open_app", "open_url", "system_status",
    "time", "date", "weather", "remember", "recall", "note", "explain",
)


class ToolClass(str, Enum):
    INTERACTIVE = "interactive"
    MISSION = "mission"


class MissionState(str, Enum):
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    #: Started as an interactive call, overran, and was handed over.
    PROMOTED = "promoted"


def classify_tool(name: str, *, interactive: tuple = INTERACTIVE_TOOLS,
                  missions: tuple = MISSION_TOOLS) -> ToolClass:
    """Predict whether this tool is worth waiting for.

    A prediction, not a fact — see the module docstring. The deadline is what
    makes being wrong survivable.
    """
    lowered = (name or "").lower()
    if any(fragment in lowered for fragment in interactive):
        return ToolClass.INTERACTIVE
    if any(fragment in lowered for fragment in missions):
        return ToolClass.MISSION
    return ToolClass.INTERACTIVE


@dataclass
class Mission:
    """One detached piece of work."""

    tool: str
    id: str = field(default_factory=lambda: f"m_{uuid.uuid4().hex[:10]}")
    started_at: float = field(default_factory=time.time)
    state: MissionState = MissionState.RUNNING
    result: str = ""
    error: str = ""
    ended_at: float | None = None
    promoted: bool = False
    _done: threading.Event = field(default_factory=threading.Event, repr=False)

    @property
    def running(self) -> bool:
        return self.state is MissionState.RUNNING

    @property
    def seconds(self) -> float:
        return (self.ended_at or time.time()) - self.started_at

    def wait(self, timeout: float | None = None) -> bool:
        return self._done.wait(timeout)

    def finish(self, result: str) -> None:
        self.result = result
        self.state = MissionState.DONE
        self.ended_at = time.time()
        self._done.set()

    def fail(self, error: str) -> None:
        self.error = error
        self.state = MissionState.FAILED
        self.ended_at = time.time()
        self._done.set()


@dataclass
class MissionReport:
    """Something to say about a mission that has finished."""

    mission_id: str
    tool: str
    text: str
    ok: bool
    seconds: float


@dataclass
class MissionRunner:
    """Runs long tools without the conversation waiting for them.

    `deadline` is the promotion threshold: how long an interactive tool may
    block a turn before it is handed over and the conversation released.
    """

    #: §14's "~1-2 seconds target" for interactive tools, with headroom. Past
    #: this the user is waiting on silence, which reads as a crash.
    deadline: float = 2.5
    #: Nothing detached may run forever. A mission with no bound is a leak
    #: with a friendly name.
    max_seconds: float = 1800.0
    max_concurrent: int = 4

    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    _running: dict = field(default_factory=dict, repr=False)
    _reports: list = field(default_factory=list, repr=False)
    started: int = 0
    promoted: int = 0
    refused: int = 0

    # ── running things ──────────────────────────────────────────────────────
    def run(self, tool: str, call, *, deadline: float | None = None):
        """Run `call()`, waiting at most `deadline` before detaching.

        Returns `(result, mission)`. Exactly one is meaningful: a result means
        it finished in time and the turn can use it; a mission means the
        conversation has been released and the answer arrives later.
        """
        limit = self.deadline if deadline is None else deadline
        mission = self.start(tool, call)
        if mission is None:
            # Nothing could be started — run it inline rather than silently
            # dropping the user's request.
            try:
                return call(), None
            except Exception as exc:  # noqa: BLE001
                return f"error: {exc}", None

        if mission.wait(limit) and mission.state is MissionState.DONE:
            with self._lock:
                # It finished in time, so it was never really a mission and
                # must not produce a report — reporting it would mean saying
                # the answer twice.
                self._reports = [r for r in self._reports
                                 if r.mission_id != mission.id]
            return mission.result, None

        if mission.running:
            mission.promoted = True
            self.promoted += 1
        return None, mission

    def start(self, tool: str, call) -> Mission | None:
        """Detach `call()` immediately. Returns None if the budget refuses."""
        with self._lock:
            live = [m for m in self._running.values() if m.running]
            if len(live) >= self.max_concurrent:
                self.refused += 1
                return None
            mission = Mission(tool=tool)
            self._running[mission.id] = mission
            self.started += 1

        def _run():
            # Detached work is exactly what an internal clock is for (P3.3.1):
            # a build that normally takes five minutes and is at nineteen is
            # worth noticing BEFORE it finishes, and the mission runner is the
            # only thing that knows one is in flight.
            try:
                from friday_core.life.clock import clock

                watch = clock().start(f"mission.{tool}")
            except Exception:  # noqa: BLE001
                watch = None
            try:
                result = call()
                mission.finish("" if result is None else str(result))
            except Exception as exc:  # noqa: BLE001
                mission.fail(str(exc))
            finally:
                if watch is not None:
                    try:
                        from friday_core.life.clock import clock

                        clock().finish(watch.id)
                    except Exception:  # noqa: BLE001
                        pass
                self._report(mission)

        threading.Thread(target=_run, daemon=True,
                         name=f"mission-{mission.tool}").start()
        return mission

    def _report(self, mission: Mission) -> None:
        with self._lock:
            self._running.pop(mission.id, None)
            self._reports.append(MissionReport(
                mission_id=mission.id, tool=mission.tool,
                text=mission.result or mission.error,
                ok=mission.state is MissionState.DONE,
                seconds=round(mission.seconds, 1)))

    # ── reporting back ──────────────────────────────────────────────────────
    def take_reports(self) -> list[MissionReport]:
        """Everything finished since the last call. Draining is destructive on
        purpose: a report said twice is worse than one said late."""
        with self._lock:
            reports, self._reports = self._reports, []
            return reports

    @property
    def pending_reports(self) -> int:
        with self._lock:
            return len(self._reports)

    @property
    def running(self) -> list[Mission]:
        with self._lock:
            return [m for m in self._running.values() if m.running]

    def reap(self, now: float | None = None) -> list[Mission]:
        """Fail anything past `max_seconds`. A mission with no bound is a leak
        with a friendly name."""
        now = now if now is not None else time.time()
        expired = [m for m in self.running
                   if now - m.started_at > self.max_seconds]
        for mission in expired:
            mission.fail(f"gave up after {self.max_seconds:.0f}s")
            self._report(mission)
        return expired

    def stats(self) -> dict:
        return {"started": self.started, "promoted": self.promoted,
                "refused": self.refused, "running": len(self.running),
                "pending_reports": self.pending_reports}


def acknowledgement(tool: str) -> str:
    """What she says instead of going silent for forty seconds.

    §14: "Running it. We can keep talking." Short, and explicit that the
    conversation is still open — the whole point is that the user does not sit
    waiting.
    """
    verb = "running" if any(f in tool.lower() for f in ("test", "build", "scan"))\
        else "working on"
    return f"{verb} that now — we can keep talking."


def report_text(report: MissionReport) -> str:
    """How a finished mission is announced mid-conversation.

    "Also," because it is an aside, not an answer: §13's worked example says
    "Also, the tests finished. Two failed." while the conversation is about
    something else entirely.
    """
    if not report.ok:
        return f"also, {report.tool} failed — {report.text}".strip()
    body = (report.text or "").strip()
    if not body:
        return f"also, {report.tool} finished."
    return f"also, {report.tool} finished. {body}"


def from_config(cfg) -> MissionRunner:
    tools = getattr(cfg, "tools", None)
    section = getattr(tools, "missions", None)

    def _get(name, default, cast=float):
        value = getattr(section, name, default) if section is not None else default
        try:
            return cast(value)
        except (TypeError, ValueError):
            return default

    return MissionRunner(
        deadline=_get("interactive_deadline_seconds", 2.5),
        max_seconds=_get("max_seconds", 1800.0),
        max_concurrent=_get("max_concurrent", 4, int),
    )
