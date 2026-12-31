"""Homeostasis — maintaining operating conditions without being told to.

P3.2.2 of plan.exucation.md, implementing `4th-talk.md` §3.

    Living systems don't wait for someone to command: maintain oxygen,
    regulate temperature, repair damage. They continuously maintain operating
    conditions.

    We should borrow the engineering idea, not claim we've built biology.

    Acceptance: an induced STT latency regression is detected as a deviation
    and produces a candidate corrective action — *without* notifying the user
    (most deviations end in quiet correction).

The interesting half is the last clause. A system that tells you about every
deviation is a monitoring dashboard with a voice, and it is worse than
silence: the thing you actually want is for the STT latency to go back to
normal, not to be informed that it did not. §3's own example ends in "inspect
metrics -> identify GPU contention -> pause workload -> remeasure -> recover",
with no line where the user is involved.

**The drive set is FIXED and not model-extensible.** §3 is explicit: "these
drives are designed by you. The LLM cannot invent a new drive like 'acquire
more GPUs' and begin a financial adventure." The plan makes it a hard
constraint — structurally enforced, not merely intended — so `Drive` is a
closed enum, the desired conditions are a module-level table, and there is no
registration function to call. A drive that can be added at runtime is a drive
that can be added by something that read a web page.

**Nothing here acts.** A deviation produces a CANDIDATE corrective action, and
candidates go to the kernel, which is what decides whether they may run (L3 —
the model proposes, the kernel disposes). This module knows what "wrong" means
and what would plausibly fix it; it does not get to do either.

**Escalation is the exception and needs a reason.** A deviation reaches the
user only when it is both severe and not correctable by anything FRIDAY is
allowed to do. Everything else is handled or endured quietly.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum

from friday_core.life.interoception import BodyReport, Reading, State


class Drive(str, Enum):
    """§3's fixed operational needs. Closed — see the module docstring."""

    SECURITY = "security"                 # must remain within policy
    INTEGRITY = "integrity"               # durable state stays consistent
    AVAILABILITY = "availability"         # critical control paths stay healthy
    RESOURCE_SAFETY = "resource_safety"   # cpu/ram/gpu/storage/thermals in bounds
    CONNECTIVITY = "connectivity"         # trusted device paths stay available
    CONTINUITY = "continuity"             # active commitments do not disappear
    PRIVACY = "privacy"                   # sensitive streams stay within policy
    KNOWLEDGE_QUALITY = "knowledge_quality"  # beliefs not left contradicted/stale


class Severity(str, Enum):
    #: Outside preferred bounds, still working.
    DRIFT = "drift"
    #: Something is being lost.
    BREACH = "breach"


#: Which readings each drive watches. A table, not a registry: adding a drive
#: means editing this file, which is the point.
WATCHES: dict[Drive, tuple[str, ...]] = {
    Drive.RESOURCE_SAFETY: ("gpu.memory", "gpu.free", "gpu.temperature",
                            "cpu", "ram", "disk"),
    Drive.AVAILABILITY: ("stt.latency", "llm.latency", "tts.latency",
                         "tool.failures", "hearing"),
}

#: What a healthy body looks like for each drive, in words. Used to say what
#: was expected, which is half of a useful deviation report.
DESIRED: dict[Drive, str] = {
    Drive.SECURITY: "every action within policy",
    Drive.INTEGRITY: "durable state consistent",
    Drive.AVAILABILITY: "stt, llm and tts responding within budget",
    Drive.RESOURCE_SAFETY: "gpu, cpu, ram, disk and thermals within bounds",
    Drive.CONNECTIVITY: "trusted devices reachable",
    Drive.CONTINUITY: "active commitments still tracked",
    Drive.PRIVACY: "sensitive streams within policy",
    Drive.KNOWLEDGE_QUALITY: "important beliefs neither contradicted nor stale",
}


@dataclass
class Correction:
    """Something that might restore the condition. A PROPOSAL.

    Never executed here. It goes to the kernel, which decides whether it may
    run — L3, the model proposes and the kernel disposes, and a drive system
    that acted directly would be a second policy path around the first.
    """

    action: str
    why: str
    #: The kernel's own vocabulary, reused so a correction is authorised by
    #: exactly the machinery every other action is.
    risk: str = "R0"
    #: Whether this can be undone. Ranked above expected value when choosing
    #: (P4.3.2 will formalise it; the ordering starts here).
    reversible: bool = True

    def as_dict(self) -> dict:
        return {"action": self.action, "why": self.why, "risk": self.risk,
                "reversible": self.reversible}


@dataclass
class Deviation:
    """Desired versus actual, and what might close the gap."""

    drive: Drive
    severity: Severity
    desired: str
    observed: str
    readings: list[str] = field(default_factory=list)
    corrections: list[Correction] = field(default_factory=list)
    detail: str = ""
    id: str = field(default_factory=lambda: f"dev_{uuid.uuid4().hex[:10]}")
    at: float = field(default_factory=time.time)

    @property
    def should_tell_the_user(self) -> bool:
        """Whether this is worth interrupting for.

        Only when it is severe AND there is nothing FRIDAY could try. A system
        that reports every deviation is a dashboard with a voice, and it is
        worse than silence — the thing wanted is for the latency to go back to
        normal, not to be told that it did not.
        """
        return self.severity is Severity.BREACH and not self.corrections

    def as_dict(self) -> dict:
        return {"id": self.id, "drive": self.drive.value,
                "severity": self.severity.value, "desired": self.desired,
                "observed": self.observed, "readings": list(self.readings),
                "corrections": [c.as_dict() for c in self.corrections],
                "detail": self.detail, "escalate": self.should_tell_the_user,
                "at": self.at}

    def __str__(self) -> str:  # pragma: no cover - debugging convenience
        return f"{self.drive.value}: wanted {self.desired}, saw {self.observed}"


# ── proposing corrections ───────────────────────────────────────────────────

def _corrections_for(reading: Reading) -> list[Correction]:
    """What might restore this particular reading.

    Deliberately a small table of specific, reversible, local moves. §3's
    worked example is "identify GPU contention -> pause workload -> remeasure",
    not "acquire more GPUs" — the whole point of a fixed drive set is that the
    corrections are fixed too, and a system that could invent them would have
    invented a drive in all but name.
    """
    name = reading.name
    holders = reading.detail or "something else on this machine"

    if name in ("gpu.memory", "gpu.free"):
        return [
            Correction("identify what is holding vram",
                       f"gpu memory is {reading.state.value} — {holders}",
                       risk="R0"),
            Correction("reduce model context or unload idle models",
                       "frees vram without touching anyone else's work",
                       risk="R1"),
        ]
    if name == "gpu.temperature":
        return [Correction("reduce concurrent gpu work",
                           "thermal headroom is gone; throttling comes next",
                           risk="R1")]
    if name in ("stt.latency", "llm.latency", "tts.latency"):
        return [
            Correction("check whether the model is fully resident in vram",
                       f"{name} is {reading.state.value}; partial residency is "
                       f"the usual cause and has caused it here before",
                       risk="R0"),
            Correction("re-measure after the current contention clears",
                       "a latency reading taken during contention measures the "
                       "contention, not the stage",
                       risk="R0"),
        ]
    if name == "tool.failures":
        return [Correction("inspect the recent failing tool calls",
                           f"tool failure rate is {reading.state.value}",
                           risk="R0")]
    if name == "hearing":
        # Deliberately NO correction. Nothing FRIDAY can do about a muted
        # microphone reaches it, and proposing one would mean a deviation that
        # is severe and uncorrectable never gets escalated — which is the one
        # case the user is supposed to hear about.
        return []
    if name == "disk":
        return [Correction("archive old raw episodes to cold storage",
                           "archival is allowed; destruction by summarisation "
                           "is not (L5)",
                           risk="R1")]
    if name in ("cpu", "ram"):
        return [Correction("identify the heaviest processes",
                           f"{name} is {reading.state.value}", risk="R0")]
    return []


def evaluate(report: BodyReport, *, beliefs=None,
             contradictions=None) -> list[Deviation]:
    """Desired versus actual, across every drive. Never acts.

    `beliefs` and `contradictions` feed KNOWLEDGE_QUALITY, which is the one
    drive whose "body" is the epistemic layer rather than the machine — §3
    lists it alongside the others precisely because a mind full of stale and
    contradicted claims is as broken as a hot GPU.
    """
    deviations: list[Deviation] = []

    for drive, watched in WATCHES.items():
        for name in watched:
            reading = report.by_name(name)
            if reading is None or reading.state in (State.HEALTHY, State.UNKNOWN):
                continue
            severity = (Severity.BREACH if reading.state is State.CRITICAL
                        else Severity.DRIFT)
            deviations.append(Deviation(
                drive=drive,
                severity=severity,
                desired=DESIRED[drive],
                observed=str(reading),
                readings=[reading.name],
                corrections=_corrections_for(reading),
                detail=reading.detail,
            ))

    deviations.extend(_knowledge_quality(beliefs, contradictions))
    return deviations


def _knowledge_quality(beliefs, contradictions) -> list[Deviation]:
    """Beliefs that are contradicted or stale.

    A separate function because its "body" is the epistemic layer, and because
    the two failures are different: a contradiction means two trusted sources
    disagree and nobody has looked; a stale belief means she is acting on
    something that expired.
    """
    out: list[Deviation] = []
    try:
        open_contradictions = (contradictions.open_contradictions()
                               if contradictions is not None else [])
    except Exception:  # noqa: BLE001
        open_contradictions = []
    if open_contradictions:
        out.append(Deviation(
            drive=Drive.KNOWLEDGE_QUALITY,
            severity=Severity.DRIFT,
            desired=DESIRED[Drive.KNOWLEDGE_QUALITY],
            observed=f"{len(open_contradictions)} unresolved contradiction(s)",
            corrections=[Correction(
                "re-check the disputed claims",
                "two trusted sources disagree and nobody has looked",
                risk="R0")],
            detail="; ".join(c.summary for c in open_contradictions[:3]),
        ))

    try:
        stale = [b for b in (beliefs or []) if b.is_stale()]
    except Exception:  # noqa: BLE001
        stale = []
    if stale:
        out.append(Deviation(
            drive=Drive.KNOWLEDGE_QUALITY,
            severity=Severity.DRIFT,
            desired=DESIRED[Drive.KNOWLEDGE_QUALITY],
            observed=f"{len(stale)} belief(s) past their expiry",
            corrections=[Correction(
                "re-verify the expired beliefs",
                "acting on an expired belief is acting on the past",
                risk="R0")],
            detail=", ".join(b.claim for b in stale[:3]),
        ))
    return out


@dataclass
class Homeostasis:
    """Continuous desired-versus-actual evaluation.

    Holds no ability to act, by construction. It reports deviations and
    proposals; something with authority decides.
    """

    #: Deviations seen, so a condition that keeps recurring is visible as a
    #: pattern rather than as a stream of identical alarms.
    history: list[Deviation] = field(default_factory=list)
    max_history: int = 200

    def check(self, report: BodyReport, *, beliefs=None,
              contradictions=None) -> list[Deviation]:
        deviations = evaluate(report, beliefs=beliefs,
                              contradictions=contradictions)
        self.history.extend(deviations)
        if len(self.history) > self.max_history:
            del self.history[:-self.max_history]
        return deviations

    def to_escalate(self, deviations) -> list[Deviation]:
        """The few that are worth interrupting for."""
        return [d for d in deviations if d.should_tell_the_user]

    def recurring(self, drive: Drive, within: float = 3600.0) -> int:
        """How often this drive has deviated recently.

        Something that deviates once is weather. Something that deviates
        fifteen times in an hour is a fault, and only the count says which.
        """
        cutoff = time.time() - within
        return len([d for d in self.history
                    if d.drive is drive and d.at >= cutoff])

    def stats(self) -> dict:
        return {"deviations": len(self.history),
                "by_drive": {d.value: len([x for x in self.history if x.drive is d])
                             for d in Drive
                             if any(x.drive is d for x in self.history)}}
