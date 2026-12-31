"""Acting on a deviation, narrowly.

Closes Phase 3's third exit criterion: "a service degradation is detected and
quietly CORRECTED without user involvement." P3.2.2 built the detection and
the proposals; nothing executed one, so "quietly corrected" was really
"quietly noticed".

This is the first place in the system where FRIDAY acts without being asked,
and the scope is deliberately the smallest thing that satisfies the criterion:

**Only R0 corrections.** Every one of them is `inspect`, `check` or
`re-measure` — they read and they do not change anything. That is not a
coincidence to be relied on, it is checked: a correction above R0 is refused
here even if the drives propose one, because the trust matrix and the kernel
exist to authorise those and this path does not go through them.

**Budgeted.** L7 already bounds initiative, and self-correction is initiative
by definition. A machine under pressure produces deviations continuously, and
an unbudgeted corrector would respond to a busy GPU by adding work to it.

**Never escalating.** §3's example ends in recovery, not in a notification,
and P3.2.2's rule already holds: the user hears about a deviation only when it
is severe AND uncorrectable. Acting quietly is the whole point.

**Recorded.** Everything attempted goes on the cognitive bus as an ACTION with
its cause attached, so "why did she run docker ps at 3am" is answerable. An
autonomous action nobody can reconstruct is indistinguishable from a bug, and
this project has spent enough time on unexplained behaviour.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

from friday_core.life.drives import Correction, Deviation, Severity

#: The only risk level this path may act at. Read-only by construction — every
#: R0 correction in the drives table inspects or re-measures.
MAX_RISK = "R0"

#: Do not retry the same correction more often than this. A deviation that
#: persists is a deviation to escalate, not to grind at.
COOLDOWN = 300.0


@dataclass
class Attempt:
    """One correction FRIDAY tried on her own."""

    correction: str
    drive: str
    why: str
    ok: bool = False
    result: str = ""
    at: float = field(default_factory=time.time)

    def as_dict(self) -> dict:
        return {"correction": self.correction, "drive": self.drive,
                "why": self.why, "ok": self.ok, "result": self.result[:300],
                "at": self.at}

    def __str__(self) -> str:  # pragma: no cover - debugging convenience
        return f"{'ok' if self.ok else 'failed'}: {self.correction} ({self.why})"


class SelfCare:
    """Runs the safe half of what homeostasis proposes."""

    def __init__(self, *, runner=None, budget=None, max_risk: str = MAX_RISK,
                 cooldown: float = COOLDOWN):
        #: `runner(correction) -> str`. Injected so this module has no way to
        #: execute anything by itself — the same discipline the drives module
        #: keeps, one layer further along.
        self.runner = runner
        self._budget = budget
        self.max_risk = max_risk
        self.cooldown = cooldown
        self._lock = threading.RLock()
        self._last: dict[str, float] = {}
        self.attempts: list[Attempt] = []
        self.max_attempts = 200
        self.refused = 0

    # ── deciding ────────────────────────────────────────────────────────────
    def actionable(self, correction: Correction) -> bool:
        """Whether this path may run it at all.

        Above R0 the answer is no, whatever the drives proposed. Those go
        through the trust matrix and the kernel, and a corrector that
        authorised its own actions would be the second policy path this
        project has repeatedly refused to build.
        """
        return correction.risk == self.max_risk and correction.reversible

    def _cool(self, key: str, now: float) -> bool:
        last = self._last.get(key)
        return last is None or now - last >= self.cooldown

    # ── acting ──────────────────────────────────────────────────────────────
    def attend(self, deviations, *, now: float | None = None) -> list[Attempt]:
        """Try the safe corrections for these deviations. Returns what it did.

        Deviations that should reach the user are skipped entirely: P3.2.2
        already decided those are severe AND uncorrectable, and attempting
        something on one would be acting on a case defined by there being
        nothing to try.
        """
        now = now if now is not None else time.time()
        done: list[Attempt] = []
        if self.runner is None:
            return done

        for deviation in deviations or []:
            if deviation.should_tell_the_user:
                continue
            for correction in deviation.corrections:
                if not self.actionable(correction):
                    continue
                key = f"{deviation.drive.value}:{correction.action}"
                with self._lock:
                    if not self._cool(key, now):
                        continue
                if not self._afford(correction.action):
                    # The budget is spent, so the next correction would be
                    # refused too. Counting one refusal per proposal rather
                    # than one per pass makes the number mean "how often was
                    # she over budget" rather than "how many options existed".
                    self.refused += 1
                    return done
                done.append(self._run(deviation, correction, key, now))
                # One correction per deviation per pass. Trying all of them at
                # once means never learning which one worked.
                break
        return done

    def _afford(self, what: str) -> bool:
        if self._budget is None:
            return True
        try:
            from friday_core.life.budget import Resource

            return self._budget.spend(Resource.AUTONOMOUS_ACTION,
                                      f"self-correction: {what}")
        except Exception:  # noqa: BLE001
            return True

    def _run(self, deviation: Deviation, correction: Correction, key: str,
             now: float) -> Attempt:
        attempt = Attempt(correction=correction.action,
                          drive=deviation.drive.value, why=correction.why,
                          at=now)
        try:
            result = self.runner(correction)
            attempt.ok = True
            attempt.result = "" if result is None else str(result)
        except Exception as exc:  # noqa: BLE001
            attempt.result = f"{type(exc).__name__}: {exc}"

        with self._lock:
            self._last[key] = now
            self.attempts.append(attempt)
            if len(self.attempts) > self.max_attempts:
                del self.attempts[:-self.max_attempts]
        self._publish(attempt)
        return attempt

    @staticmethod
    def _publish(attempt: Attempt) -> None:
        """Put it on the bus. "Why did she run docker ps at 3am" has to be
        answerable — an autonomous action nobody can reconstruct is
        indistinguishable from a bug."""
        try:
            from friday_core.cognition import ir
            from friday_core.cognition.bus import bus

            bus().publish(ir.Event(
                type=ir.EventType.ACTION, action=attempt.correction,
                entity=f"friday.selfcare.{attempt.drive}",
                value="ok" if attempt.ok else "failed",
                detail=attempt.why, source="system"))
        except Exception:  # noqa: BLE001
            pass

    def stats(self) -> dict:
        return {"attempts": len(self.attempts),
                "succeeded": len([a for a in self.attempts if a.ok]),
                "refused_by_budget": self.refused,
                "recent": [a.as_dict() for a in self.attempts[-10:]]}


def default_runner(correction) -> str:
    """Carry out one R0 correction.

    Every branch READS. Nothing here starts, stops, kills or writes anything,
    which is what makes the whole path safe to run without asking — and it is
    a property of this function, not a promise about the drives table, so a
    correction added later cannot quietly widen it.
    """
    action = (correction.action or "").lower()

    if "holding vram" in action or "heaviest processes" in action:
        from friday_core.life.interoception import sense

        report = sense().read(force=True)
        held = [r for r in report.readings if r.detail and "held by" in r.detail]
        return held[0].detail if held else report.describe()

    if "resident in vram" in action:
        from friday_core.observability.doctor import ollama_residency

        residency = ollama_residency()
        return str(residency)

    if "re-measure" in action:
        from friday_core.life.interoception import sense

        return sense().read(force=True).describe()

    if "failing tool calls" in action:
        from friday_core.life.capabilities import self_model

        weakest = self_model().weakest()
        return "; ".join(p.describe() for p in weakest) or "nothing measured yet"

    if "disputed claims" in action:
        from friday_core import epistemics

        found = epistemics.scan()
        return f"{len(found)} new contradiction(s) after re-checking"

    if "expired beliefs" in action:
        from friday_core import epistemics

        stale = [b.claim for b in epistemics.graph().beliefs() if b.is_stale()]
        return f"expired: {', '.join(stale)}" if stale else "nothing expired"

    # An R0 correction with no reader is a correction nobody implemented.
    # Saying so is better than pretending it ran.
    raise NotImplementedError(f"no reader for {correction.action!r}")


_SELFCARE: SelfCare | None = None
_LOCK = threading.Lock()


def selfcare() -> SelfCare:
    global _SELFCARE
    with _LOCK:
        if _SELFCARE is None:
            from friday_core.life.budget import budget

            _SELFCARE = SelfCare(runner=default_runner, budget=budget())
        return _SELFCARE


def reset() -> None:
    global _SELFCARE
    with _LOCK:
        _SELFCARE = None
