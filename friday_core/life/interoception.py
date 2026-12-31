"""Interoception — what FRIDAY can feel about her own body.

P3.2.1 of plan.exucation.md, implementing `4th-talk.md` §4.

    Humans perceive the external world, but also internal body state. FRIDAY
    should too.

    Then FRIDAY can literally answer "How are you running?" with real
    evidence: "Everything important is healthy. GPU usage is high because
    NightOps is running, but realtime voice still has reserved capacity."

    That is much more interesting than returning `nvidia-smi`.

The last line is the specification. Anyone can print a number. What §4 asks
for is the INTERPRETATION: which numbers matter, what they mean together, and
what is causing the ones that look wrong. A self-model, not a dashboard.

**This module exists because of an incident.** Earlier in this project the
model was running at 58% VRAM and 42% CPU because a background job held
21.8GB, and turns went from nine seconds to fifty. It was found by hand, after
the fact, by someone who thought to look — because nothing was watching. Every
signal needed was available the whole time.

Three rules carried over from the epistemic work, for the same reasons:

**UNKNOWN is a state, not a zero.** A sense that cannot be read says so. A GPU
probe that fails and reports 0% looks like an idle GPU, which is the most
dangerous possible misreading of a machine that is actually saturated.

**A reading is a measurement, not a number.** It has a time and a source. A
metric with no timestamp is a claim about now that might be an hour old.

**Attribution is the point.** "GPU at 88%" is a fact. "GPU at 88%, 22.4GB held
by python (pid 5612)" is the same fact with the diagnosis attached, and it is
the difference between a metric and a self-model. It is also, precisely, what
had to be worked out by hand during the incident.
"""
from __future__ import annotations

import shutil
import subprocess
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

#: Probes get this long. A sense that hangs is worse than one that fails:
#: `nvidia-smi` can block for seconds on a busy machine, and interoception
#: must never be the reason a turn is slow.
PROBE_TIMEOUT = 1.5


class State(str, Enum):
    HEALTHY = "healthy"
    #: Working, but with less headroom than it should have.
    PRESSURED = "pressured"
    #: Something is being lost — dropped audio, evicted models, failed calls.
    CRITICAL = "critical"
    #: Could not be read. NOT zero, and not healthy.
    UNKNOWN = "unknown"


#: Worst first. Used to answer "how am I running?" in one word.
SEVERITY = (State.CRITICAL, State.PRESSURED, State.UNKNOWN, State.HEALTHY)


@dataclass
class Reading:
    """One measurement of one thing, at a time, from a source."""

    name: str
    value: float | None = None
    unit: str = ""
    state: State = State.UNKNOWN
    #: What is causing it, when that is knowable. The difference between a
    #: metric and a diagnosis.
    detail: str = ""
    source: str = ""
    at: float = field(default_factory=time.time)

    @property
    def known(self) -> bool:
        return self.state is not State.UNKNOWN and self.value is not None

    def age(self, now: float | None = None) -> float:
        return (now if now is not None else time.time()) - self.at

    def as_dict(self) -> dict:
        return {"name": self.name, "value": self.value, "unit": self.unit,
                "state": self.state.value, "detail": self.detail,
                "source": self.source, "at": self.at}

    def __str__(self) -> str:  # pragma: no cover - debugging convenience
        if not self.known:
            return f"{self.name}: unknown ({self.detail or 'not readable'})"
        return f"{self.name}: {self.value:g}{self.unit} [{self.state.value}]"


@dataclass
class BodyReport:
    """Everything sensed, and what it adds up to."""

    readings: list[Reading] = field(default_factory=list)
    at: float = field(default_factory=time.time)

    def by_name(self, name: str) -> Reading | None:
        return next((r for r in self.readings if r.name == name), None)

    def in_state(self, state: State) -> list[Reading]:
        return [r for r in self.readings if r.state is state]

    @property
    def worst(self) -> State:
        for state in SEVERITY:
            if any(r.state is state for r in self.readings):
                return state
        return State.UNKNOWN

    @property
    def healthy(self) -> bool:
        """Whether anything is actually wrong.

        UNKNOWN does not count as unhealthy — a probe that could not run is a
        gap in perception, not a fault in the body, and conflating the two
        makes every machine without a GPU permanently ill.
        """
        return not self.in_state(State.CRITICAL) and not self.in_state(State.PRESSURED)

    def describe(self) -> str:
        """§4's answer, assembled from structure.

        Never written by a model. The point of the module is that this is
        derivable, and a sentence a model produced about metrics it was shown
        would be a guess about numbers we already have exactly.
        """
        critical = self.in_state(State.CRITICAL)
        pressured = self.in_state(State.PRESSURED)
        unknown = self.in_state(State.UNKNOWN)

        if critical:
            parts = [f"{r.name} is critical" + (f" — {r.detail}" if r.detail else "")
                     for r in critical]
            lead = "; ".join(parts)
        elif pressured:
            parts = [f"{r.name} is under pressure"
                     + (f" — {r.detail}" if r.detail else "") for r in pressured]
            lead = "everything important is working. " + "; ".join(parts)
        else:
            lead = "everything important is healthy."

        if unknown:
            lead += (f" ({', '.join(r.name for r in unknown)} "
                     f"{'is' if len(unknown) == 1 else 'are'} not readable)")
        return lead

    def as_dict(self) -> dict:
        return {"at": self.at, "state": self.worst.value,
                "healthy": self.healthy, "summary": self.describe(),
                "readings": [r.as_dict() for r in self.readings]}


# ── probes ──────────────────────────────────────────────────────────────────

def _run(command: list[str]) -> str | None:
    try:
        result = subprocess.run(command, capture_output=True, text=True,
                                timeout=PROBE_TIMEOUT, check=False)
    except Exception:  # noqa: BLE001
        return None
    return result.stdout if result.returncode == 0 else None


def gpu() -> list[Reading]:
    """VRAM, utilisation, temperature — and WHO is holding the memory.

    The attribution is the part that matters. During the incident this module
    exists because of, "GPU busy" was visible and useless; "22.4GB held by
    python" was the answer, and it took a person to go and find it.
    """
    if not shutil.which("nvidia-smi"):
        return [Reading("gpu", detail="no nvidia-smi on this machine",
                        source="nvidia-smi")]

    out = _run(["nvidia-smi",
                "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits"])
    if not out or not out.strip():
        return [Reading("gpu", detail="nvidia-smi did not answer",
                        source="nvidia-smi")]

    try:
        used, total, util, temp = [float(x) for x in
                                   out.strip().splitlines()[0].split(",")]
    except Exception:  # noqa: BLE001
        return [Reading("gpu", detail="could not parse nvidia-smi",
                        source="nvidia-smi")]

    percent = (used / total * 100.0) if total else 0.0
    holders = _gpu_processes()
    detail = holders or ""
    readings = [
        Reading("gpu.memory", round(percent, 1), "%",
                _threshold(percent, 80, 93), detail, "nvidia-smi"),
        Reading("gpu.utilisation", util, "%", _threshold(util, 90, 99),
                holders, "nvidia-smi"),
        Reading("gpu.temperature", temp, "C", _threshold(temp, 80, 90), "",
                "nvidia-smi"),
    ]
    # Free VRAM is what decides whether the model can stay resident, and it is
    # the number that actually predicts a slow turn.
    free = total - used
    readings.append(Reading(
        "gpu.free", round(free / 1024.0, 1), "GB",
        State.CRITICAL if free < 2048 else
        State.PRESSURED if free < 6144 else State.HEALTHY,
        detail, "nvidia-smi"))
    return readings


def _gpu_processes() -> str:
    out = _run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader,nounits"])
    if not out or not out.strip():
        return ""
    holders = []
    for line in out.strip().splitlines()[:4]:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            try:
                holders.append(f"{parts[1].split('/')[-1]} (pid {parts[0]}) "
                               f"{float(parts[2]) / 1024:.1f}GB")
            except ValueError:
                continue
    return "held by " + ", ".join(holders) if holders else ""


def machine() -> list[Reading]:
    """CPU, RAM and disk. The ordinary organs."""
    try:
        import psutil
    except Exception:  # noqa: BLE001
        return [Reading("machine", detail="psutil unavailable", source="psutil")]

    readings = []
    try:
        cpu_percent = psutil.cpu_percent(interval=0.05)
        readings.append(Reading("cpu", cpu_percent, "%",
                                _threshold(cpu_percent, 85, 97), "", "psutil"))
    except Exception:  # noqa: BLE001
        readings.append(Reading("cpu", detail="not readable", source="psutil"))

    try:
        memory = psutil.virtual_memory()
        readings.append(Reading("ram", memory.percent, "%",
                                _threshold(memory.percent, 85, 95),
                                f"{memory.available / 1e9:.1f}GB free", "psutil"))
    except Exception:  # noqa: BLE001
        readings.append(Reading("ram", detail="not readable", source="psutil"))

    try:
        usage = psutil.disk_usage("/")
        readings.append(Reading("disk", usage.percent, "%",
                                _threshold(usage.percent, 90, 97),
                                f"{usage.free / 1e9:.0f}GB free", "psutil"))
    except Exception:  # noqa: BLE001
        readings.append(Reading("disk", detail="not readable", source="psutil"))
    return readings


def pipeline(spans=None) -> list[Reading]:
    """Stage latencies and the tool failure rate, from Phase 0's spans.

    Derived from what already happened rather than probed. §4 lists LLM, STT
    and TTS latency among the internal senses, and the black box has been
    recording all three since Phase 0 — asking the system to measure them
    again would be a second answer to a question already answered.
    """
    try:
        if spans is None:
            from friday_core.observability.spans import collector

            spans = collector().spans()
    except Exception:  # noqa: BLE001
        return []

    readings = []
    for name, prefix, soft, hard in (("stt.latency", "stt.", 1200, 3000),
                                     ("llm.latency", "llm.", 4000, 15000),
                                     ("tts.latency", "tts.", 1500, 4000)):
        durations = [s.duration_ms for s in spans
                     if s.name.startswith(prefix) and s.duration_ms is not None]
        if not durations:
            readings.append(Reading(name, detail="no turns recorded yet",
                                    source="spans"))
            continue
        median = sorted(durations)[len(durations) // 2]
        readings.append(Reading(name, round(median, 1), "ms",
                                _threshold(median, soft, hard),
                                f"median of {len(durations)}", "spans"))

    tools = [s for s in spans if s.name.startswith("tool.")]
    if tools:
        failed = len([s for s in tools if getattr(s, "failed", False)])
        rate = failed / len(tools) * 100.0
        readings.append(Reading("tool.failures", round(rate, 1), "%",
                                _threshold(rate, 10, 30),
                                f"{failed} of {len(tools)}", "spans"))
    return readings


def _threshold(value: float, soft: float, hard: float) -> State:
    if value >= hard:
        return State.CRITICAL
    if value >= soft:
        return State.PRESSURED
    return State.HEALTHY


def hearing() -> list[Reading]:
    """Whether the microphone is delivering sound or silence.

    Found by measuring: every input device on this machine returned frames at
    the expected rate with a peak of exactly 0.000000, while the mixer read
    100% and unmuted. The capture device was open, every counter said healthy,
    and she was deaf.

    Nothing could see it, because "frames are arriving" was the only question
    anything asked. A quiet room has a noise floor; digital silence does not,
    and the difference is one comparison per frame.
    """
    try:
        from friday_core.realtime.capture import capture_stream

        stream = capture_stream()
    except Exception:  # noqa: BLE001
        return []
    if stream is None or not stream.is_open:
        return []

    stats = stream.stats
    if stats.frames < 50:
        return [Reading("hearing", detail="not enough audio yet",
                        source="capture")]
    percent = stats.silent_ratio * 100.0
    return [Reading(
        "hearing", round(percent, 1), "% silent",
        State.CRITICAL if stats.deaf else State.HEALTHY,
        ("the microphone is delivering digital silence — check that it is "
         "unmuted and selected as the input device") if stats.deaf else "",
        "capture")]


DEFAULT_PROBES: tuple[Callable[[], list[Reading]], ...] = (gpu, machine, pipeline,
                                                           hearing)


class InternalSense:
    """Continuous perception of FRIDAY's own state."""

    def __init__(self, probes=DEFAULT_PROBES, *, cache_seconds: float = 2.0):
        self.probes = tuple(probes)
        #: Readings are reused for this long. Sensing is cheap but not free,
        #: and `nvidia-smi` on a saturated machine is not cheap at all — a
        #: self-model that slows the system down to observe it is measuring
        #: something it caused.
        self.cache_seconds = cache_seconds
        self._last: BodyReport | None = None

    def read(self, *, force: bool = False) -> BodyReport:
        now = time.time()
        if (not force and self._last is not None
                and now - self._last.at < self.cache_seconds):
            return self._last

        readings: list[Reading] = []
        for probe in self.probes:
            try:
                readings.extend(probe() or [])
            except Exception as exc:  # noqa: BLE001
                # A failing probe is a gap in perception, not a fault. It says
                # so and the rest of the body is still sensed.
                readings.append(Reading(getattr(probe, "__name__", "probe"),
                                        detail=f"probe failed: {exc}",
                                        source="internal_sense"))
        self._last = BodyReport(readings=readings, at=now)
        return self._last

    def how_are_you_running(self) -> str:
        return self.read().describe()


_SENSE: InternalSense | None = None


def sense() -> InternalSense:
    global _SENSE
    if _SENSE is None:
        _SENSE = InternalSense()
    return _SENSE
