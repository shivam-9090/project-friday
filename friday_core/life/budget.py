"""Being capable is not a reason to act.

P3.3.4 of plan.exucation.md, enforcing Law L7 and `4th-talk.md` §18.

    Initiative budgets bound autonomous actions, interruptions, and resource
    use.

    Acceptance: exceeding a budget blocks further autonomous action and
    records why. Budgets are observable in the dashboard.

Two budgets already exist in this system and both were written for the same
reason: the preemptive generator turns itself off when its hit rate drops, and
the backchannel manager refuses to speak more than once every eight seconds.
Each was invented locally because each feature could obviously misbehave. This
is that pattern made general and given a name, so the next autonomous
behaviour does not have to rediscover it.

**A budget bounds INITIATIVE, not obedience.** Something the user asked for is
never blocked here — refusing a direct request because an internal counter is
full is a system arguing with the person it works for. What is bounded is what
FRIDAY starts on her own: notifications, background work, speculative
generation, self-corrections.

**Exceeding a budget must be visible.** A silent block is indistinguishable
from a broken feature, and someone will spend an afternoon debugging a
notification that never arrives because a counter was full. Every refusal is
recorded with which budget and by how much.

**The windows are rolling, not calendar.** Six interruptions between 09:55 and
10:05 is six interruptions in ten minutes, whatever the hourly total says, and
a counter that resets on the hour lets exactly that through twice.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum


class Resource(str, Enum):
    """What is being spent. §18's list."""

    #: Actions FRIDAY starts without being asked.
    AUTONOMOUS_ACTION = "autonomous_action"
    #: Anything that takes the user's attention.
    INTERRUPTION = "interruption"
    #: Model calls she chose to make.
    GPU = "gpu"
    #: Outbound requests.
    NETWORK = "network"
    #: Push notifications.
    NOTIFICATION = "notification"


@dataclass
class Limit:
    """How much of a resource may be spent in a rolling window."""

    resource: Resource
    allowance: int
    window: float = 3600.0

    def describe(self) -> str:
        return (f"{self.allowance} {self.resource.value.replace('_', ' ')}(s) "
                f"per {_window(self.window)}")


#: The defaults. Deliberately mean: §18's whole point is that the failure mode
#: of an autonomous system is doing too much, and a budget generous enough
#: never to bind is a budget that has never been tested.
DEFAULTS = (
    Limit(Resource.INTERRUPTION, allowance=6, window=3600.0),
    Limit(Resource.AUTONOMOUS_ACTION, allowance=30, window=3600.0),
    Limit(Resource.NOTIFICATION, allowance=10, window=3600.0),
    Limit(Resource.GPU, allowance=60, window=3600.0),
    Limit(Resource.NETWORK, allowance=200, window=3600.0),
)


@dataclass
class Refusal:
    """A blocked initiative, and why."""

    resource: Resource
    spent: int
    allowance: int
    window: float
    what: str = ""
    at: float = field(default_factory=time.time)

    def __str__(self) -> str:
        return (f"{self.what or self.resource.value} refused: "
                f"{self.spent}/{self.allowance} "
                f"{self.resource.value.replace('_', ' ')}(s) "
                f"already used in the last {_window(self.window)}")

    def as_dict(self) -> dict:
        return {"resource": self.resource.value, "spent": self.spent,
                "allowance": self.allowance, "what": self.what,
                "at": self.at, "summary": str(self)}


class InitiativeBudget:
    """What FRIDAY may start on her own, and how much of it."""

    def __init__(self, limits=DEFAULTS):
        self._lock = threading.RLock()
        self.limits = {l.resource: l for l in limits}
        self._spent: dict[Resource, deque] = {r: deque() for r in Resource}
        #: Kept, because a silent block is indistinguishable from a broken
        #: feature and someone will debug the wrong thing for an afternoon.
        self.refusals: list[Refusal] = []
        self.max_refusals = 200

    # ── spending ────────────────────────────────────────────────────────────
    def may(self, resource: Resource, *, now: float | None = None) -> bool:
        """Whether there is room. Does not spend."""
        return self.remaining(resource, now=now) > 0

    def spend(self, resource: Resource, what: str = "", *,
              now: float | None = None) -> bool:
        """Take one unit if there is room. Returns whether it was allowed.

        Refusals are recorded; grants are not. A log of everything that went
        fine is a log nobody reads, and the interesting events here are all
        refusals.
        """
        now = now if now is not None else time.time()
        with self._lock:
            limit = self.limits.get(resource)
            if limit is None:
                # Unbudgeted resources are unbounded, which is a decision
                # someone made by not adding a limit — not a loophole to close
                # silently. Adding a limit is how it becomes bounded.
                return True

            self._prune(resource, now, limit.window)
            spent = len(self._spent[resource])
            if spent >= limit.allowance:
                refusal = Refusal(resource=resource, spent=spent,
                                  allowance=limit.allowance,
                                  window=limit.window, what=what, at=now)
                self.refusals.append(refusal)
                if len(self.refusals) > self.max_refusals:
                    del self.refusals[:-self.max_refusals]
                return False

            self._spent[resource].append(now)
            return True

    def remaining(self, resource: Resource, *, now: float | None = None) -> int:
        now = now if now is not None else time.time()
        with self._lock:
            limit = self.limits.get(resource)
            if limit is None:
                return 1 << 30
            self._prune(resource, now, limit.window)
            return max(0, limit.allowance - len(self._spent[resource]))

    def _prune(self, resource: Resource, now: float, window: float) -> None:
        """Rolling, not calendar. Six interruptions between 09:55 and 10:05 is
        six in ten minutes, and an hourly reset lets exactly that through
        twice."""
        spent = self._spent[resource]
        cutoff = now - window
        while spent and spent[0] < cutoff:
            spent.popleft()

    # ── reading ─────────────────────────────────────────────────────────────
    def exhausted(self, now: float | None = None) -> list[Resource]:
        return [r for r in self.limits if self.remaining(r, now=now) == 0]

    def describe(self, now: float | None = None) -> str:
        empty = self.exhausted(now)
        if not empty:
            return "within budget."
        return "out of budget: " + ", ".join(
            f"{r.value.replace('_', ' ')} ({self.limits[r].describe()})"
            for r in empty)

    def as_dict(self, now: float | None = None) -> dict:
        return {
            "limits": {r.value: {"allowance": l.allowance,
                                 "window": l.window,
                                 "remaining": self.remaining(r, now=now)}
                       for r, l in self.limits.items()},
            "exhausted": [r.value for r in self.exhausted(now)],
            "recent_refusals": [r.as_dict() for r in self.refusals[-10:]],
            "summary": self.describe(now),
        }


def _window(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f}s"
    if seconds < 5400:
        return f"{seconds / 60:.0f} minutes"
    return f"{seconds / 3600:.0f} hour(s)"


_BUDGET: InitiativeBudget | None = None
_LOCK = threading.Lock()


def budget() -> InitiativeBudget:
    global _BUDGET
    with _LOCK:
        if _BUDGET is None:
            _BUDGET = InitiativeBudget()
        return _BUDGET


def reset() -> None:
    global _BUDGET
    with _LOCK:
        _BUDGET = None
