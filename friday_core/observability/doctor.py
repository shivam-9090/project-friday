"""`friday doctor` — one screen that says whether FRIDAY is well.

P0.5.3 of plan.exucation.md, implementing `friday-black-boc.md` §12.

The question this answers is the one asked at the start of every debugging
session: *is it broken, and if so where?* Today that costs a process listing,
an ollama query, three log files and some guessing. It should cost one command.

Two design rules.

**Every check is independent and non-fatal.** A doctor that crashes because
Redis is down is useless precisely when it is needed. Each probe catches its
own failures and reports DOWN rather than raising.

**Statistics come from recorded traces, not from impressions.** "TTS feels
flaky lately" is not actionable; "TTS-001 in 7 of the last 100 turns, first
seen 00:47" is. That distinction is the entire reason Phase 0 exists.

Includes the Incident D check — a model only partially resident in VRAM, which
silently made replies several times slower while startup cheerfully logged
"brain resident in vram". That check is canonical HERE; `Brain.vram_residency`
delegates to it, so the two can never drift into disagreeing.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import requests

from friday_core.observability.analyzer import analyze
from friday_core.observability.errors import FridayError
from friday_core.observability.incidents import store as incident_store
from friday_core.observability.spans import Span, SpanStatus, collector

HEALTHY = "HEALTHY"
DEGRADED = "DEGRADED"
DOWN = "DOWN"
UNKNOWN = "UNKNOWN"


@dataclass
class ComponentHealth:
    name: str
    status: str
    detail: str = ""

    def line(self, width: int = 20) -> str:
        return f"{self.name:<{width}} {self.status:<9} {self.detail}".rstrip()


@dataclass
class TurnStats:
    """What the last N turns actually did."""

    total: int = 0
    successful: int = 0
    fallback: int = 0
    failed: int = 0
    ignored: int = 0
    top_failure: FridayError | None = None
    top_failure_count: int = 0
    top_failure_first_seen: float | None = None
    top_failure_component: str = ""
    p50_ms: float = 0.0
    p95_ms: float = 0.0


# ── residency (Incident D) ──────────────────────────────────────────────────

def ollama_residency(host: str, model: str) -> tuple[int, int] | None:
    """(bytes_in_vram, total_bytes) for `model`, or None if unknown.

    When the GPU is already full ollama does not error — it loads the overflow
    into system RAM and runs those layers on the CPU. Measured here with an
    unrelated job holding 21.8GB: gpt-oss:20b ran 58% VRAM / 42% CPU and turn
    latency went from ~9s to 50s+, while nothing anywhere reported a problem.
    """
    try:
        response = requests.get(f"{host.rstrip('/')}/api/ps", timeout=5)
        response.raise_for_status()
        for entry in response.json().get("models") or []:
            if entry.get("name") == model or entry.get("model") == model:
                total = int(entry.get("size") or 0)
                vram = int(entry.get("size_vram") or 0)
                if total > 0:
                    return vram, total
    except Exception:  # noqa: BLE001 — a probe must never raise
        pass
    return None


# ── probes ──────────────────────────────────────────────────────────────────

def check_api(url: str = "http://127.0.0.1:8000") -> ComponentHealth:
    try:
        started = time.monotonic()
        response = requests.get(f"{url}/health/live", timeout=3)
        elapsed = (time.monotonic() - started) * 1000
        if response.status_code == 200:
            return ComponentHealth("Runtime", HEALTHY, f"{elapsed:.0f}ms")
        return ComponentHealth("Runtime", DEGRADED, f"HTTP {response.status_code}")
    except Exception as exc:  # noqa: BLE001
        return ComponentHealth("Runtime", DOWN, type(exc).__name__)


def check_model(host: str = "http://localhost:11434",
                model: str = "gpt-oss:20b") -> list[ComponentHealth]:
    """Reachability, plus the residency check that Incident D needed."""
    try:
        response = requests.get(f"{host.rstrip('/')}/api/tags", timeout=5)
        response.raise_for_status()
        names = [m["name"] for m in response.json().get("models", [])]
    except Exception as exc:  # noqa: BLE001
        return [ComponentHealth("Model host", DOWN, f"{type(exc).__name__} at {host}")]

    out = [ComponentHealth("Model host", HEALTHY, host)]
    if model not in names:
        out.append(ComponentHealth("Model", DOWN, f"{model} not loaded"))
        return out

    residency = ollama_residency(host, model)
    if residency is None:
        out.append(ComponentHealth("Model", UNKNOWN, f"{model}, residency unknown"))
        return out

    vram, total = residency
    pct = round(100 * vram / total)
    if pct >= 99:
        out.append(ComponentHealth(
            "Model", HEALTHY, f"{model}, {pct}% in VRAM"))
    else:
        out.append(ComponentHealth(
            "Model", DEGRADED,
            f"{model}, only {pct}% in VRAM ({vram / 1e9:.1f}/{total / 1e9:.1f}GB) — "
            f"the rest runs on CPU, so replies will be several times slower. "
            f"Free GPU memory and restart."))
    return out


def check_stage_from_traces(name: str, prefix: str,
                            spans: list[Span]) -> ComponentHealth:
    """Health of a pipeline stage, derived from what it has actually done.

    An opinion about TTS is worth nothing; a failure rate over the last N turns
    is worth acting on.
    """
    relevant = [s for s in spans if s.name.startswith(prefix)]
    if not relevant:
        return ComponentHealth(name, UNKNOWN, "no recent activity")
    failures = [s for s in relevant if s.status == SpanStatus.ERROR]
    rate = len(failures) / len(relevant)
    durations = sorted(s.duration_ms for s in relevant if s.duration_ms is not None)
    median = durations[len(durations) // 2] if durations else 0.0
    detail = f"{median:.0f}ms median, {len(relevant)} calls"
    if rate == 0:
        return ComponentHealth(name, HEALTHY, detail)
    status = DEGRADED if rate < 0.25 else DOWN
    return ComponentHealth(name, status, f"{rate:.1%} failures, {detail}")


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round((pct / 100) * (len(ordered) - 1))))
    return ordered[index]


def turn_stats(limit: int = 100, spans: list[Span] | None = None) -> TurnStats:
    """What the last `limit` turns did, from recorded traces."""
    spans = list(spans if spans is not None else collector().spans())
    turns = sorted([s for s in spans if s.name == "voice.turn"],
                   key=lambda s: s.start_ns)[-limit:]
    stats = TurnStats(total=len(turns))
    if not turns:
        return stats

    durations: list[float] = []
    for turn in turns:
        outcome = str(turn.attributes.get("outcome", ""))
        if turn.duration_ms is not None:
            durations.append(turn.duration_ms)
        if outcome in ("ignored", "no_audio", "dropped_no_wake_word"):
            stats.ignored += 1
        elif outcome == "silent_failure":
            stats.failed += 1
        elif outcome in ("spoken", "answered", "acknowledged", "slept",
                         "shutdown", "interrupted", "nothing_to_say"):
            stats.successful += 1
        else:
            stats.failed += 1

    trace_ids = {t.trace_id for t in turns}
    counts: dict[FridayError, list[float]] = {}
    components: dict[FridayError, str] = {}
    for trace_id in trace_ids:
        diagnosis = analyze(trace_id,
                            spans=[s for s in spans if s.trace_id == trace_id])
        if not diagnosis.failed or diagnosis.primary_failure is None:
            continue
        counts.setdefault(diagnosis.primary_failure, []).append(
            min((s.start_ns for s in spans if s.trace_id == trace_id), default=0))
        components.setdefault(diagnosis.primary_failure,
                              diagnosis.responsible_component)

    # Incidents catch failures no span reported (the silent-turn class).
    for incident in incident_store().all():
        if incident.trace_id in trace_ids:
            counts.setdefault(incident.primary_failure, []).append(0)
            components.setdefault(incident.primary_failure,
                                  incident.responsible_component)

    if counts:
        top = max(counts.items(), key=lambda kv: len(kv[1]))
        stats.top_failure = top[0]
        stats.top_failure_count = len(top[1])
        stats.top_failure_component = components.get(top[0], top[0].component)

    stats.p50_ms = _percentile(durations, 50)
    stats.p95_ms = _percentile(durations, 95)
    stats.fallback = max(0, stats.total - stats.successful - stats.failed - stats.ignored)
    return stats


# ── the report ──────────────────────────────────────────────────────────────

def diagnose_last_turn() -> str:
    """`friday doctor --turn last`."""
    from friday_core.observability.analyzer import analyze_latest
    from friday_core.observability.explain import explain

    diagnosis = analyze_latest()
    if diagnosis is None:
        return "No turns recorded yet."
    lines = [diagnosis.summary(), ""]
    lines.append(explain(diagnosis).text)
    if diagnosis.failed:
        lines.append("")
        lines.append("Evidence:")
        lines.extend(f"  {item}" for item in diagnosis.evidence)
    return "\n".join(lines)


def capture_health() -> dict:
    """Microphone-device telemetry (P1.2.1).

    The acceptance criterion for the persistent audio session is stated as a
    number in telemetry — "20-turn conversation with zero microphone
    recreations" — so the number has to be readable from outside the process
    that owns the device, not inferred from behaviour.
    """
    from friday_core.realtime.capture import capture_stream

    stream = capture_stream()
    if stream is None:
        return {"open": False, "installed": False}
    payload = stream.stats.as_dict()
    payload["installed"] = True
    payload["open"] = stream.is_open
    return payload


def speculation_lines(stats: dict | None) -> list[str]:
    """Preemptive-generation telemetry (P1.3.2).

    The acceptance criterion counts discarded generations, so they are shown
    next to the saving they bought. A hit rate reported without its misses is
    how a feature that costs more than it saves looks excellent in its own
    telemetry.
    """
    if not stats or not stats.get("attempts"):
        return []
    lines = ["", "Preemptive generation:"]
    lines.append(f"  Attempts        {stats['attempts']}")
    lines.append(f"  Hits            {stats['hits']} ({stats['hit_rate']:.0%})")
    lines.append(f"  Discarded       {stats['misses']}")
    if stats.get("refused"):
        lines.append(f"  Refused         {stats['refused']} (budget)")
    lines.append(f"  Mean saving     {stats['mean_saved_ms']:.0f}ms per attempt")
    if not stats.get("enabled", True):
        lines.append(f"  OFF             {stats.get('disabled_reason', '')}")
    return lines


def capture_lines() -> list[str]:
    health = capture_health()
    if not health.get("installed"):
        return ["", "Microphone:       not opened in this process"]

    lines = ["", "Microphone:"]
    lines.append(f"  Device opens    {health['opens']}")
    # A recreation is not automatically a fault, but an unexplained one is:
    # every reopen means the device was shut, and audio during a shut device
    # does not exist — that is the gap the pre-roll cannot recover.
    verdict = "" if health["recreations"] == 0 else "  <- audio was lost here"
    lines.append(f"  Recreations     {health['recreations']}{verdict}")
    lines.append(f"  Subscribers     {health['subscribers']}")
    lines.append(f"  Frames          {health['frames']}")
    if health["dropped"]:
        lines.append(f"  Dropped         {health['dropped']} (a consumer fell behind)")
    if health["last_error"]:
        lines.append(f"  Last reopen     {health['last_error']}")
    return lines


def report(*, api_url: str = "http://127.0.0.1:8000",
           model_host: str = "http://localhost:11434",
           model: str = "gpt-oss:20b",
           limit: int = 100,
           probes: list[Callable[[], ComponentHealth]] | None = None) -> str:
    """The full one-screen diagnostic."""
    spans = collector().spans()

    components: list[ComponentHealth] = []
    if probes is not None:
        for probe in probes:
            try:
                components.append(probe())
            except Exception as exc:  # noqa: BLE001
                components.append(ComponentHealth("probe", DOWN, str(exc)))
    else:
        components.append(check_api(api_url))
        components.extend(check_model(model_host, model))
        components.append(check_stage_from_traces("STT", "stt.", spans))
        components.append(check_stage_from_traces("TTS", "tts.", spans))
        components.append(check_stage_from_traces("Audio out", "audio.playback", spans))
        components.append(check_stage_from_traces("Tools", "tool.", spans))

    stats = turn_stats(limit, spans=spans)

    lines = ["FRIDAY DIAGNOSTIC", ""]
    width = max((len(c.name) for c in components), default=12) + 2
    lines.extend(c.line(width) for c in components)

    lines.append("")
    if stats.total == 0:
        lines.append("No turns recorded yet.")
    else:
        lines.append(f"Last {stats.total} turns:")
        lines.append(f"  Successful        {stats.successful}")
        lines.append(f"  Not addressed     {stats.ignored}")
        lines.append(f"  Failed            {stats.failed}")
        lines.append(f"  Median            {stats.p50_ms:.0f}ms")
        lines.append(f"  p95               {stats.p95_ms:.0f}ms")
        if stats.top_failure is not None:
            lines.append("")
            lines.append(f"Top failure:      {stats.top_failure.code} "
                         f"{stats.top_failure.description}")
            lines.append(f"  Occurrences     {stats.top_failure_count}")
            lines.append(f"  Likely component {stats.top_failure_component}")

    lines.extend(capture_lines())

    # The verdict must reflect the TURNS as well as the probes. Reporting
    # "everything important is healthy" while 3 of the last 16 turns failed is
    # the same false-health claim as logging "brain resident in vram" for a
    # model running half on the CPU.
    unhealthy = [c for c in components if c.status in (DEGRADED, DOWN)]
    problems = [f"{c.name} is {c.status.lower()}" for c in unhealthy]

    # Surface a build regression here rather than making the user think to ask
    # — "when did this start?" is the immediate next question after "what is
    # failing?", and the answer is already computable.
    try:
        from pathlib import Path as _Path

        from friday_core.observability.regression import detect as _detect

        regression = _detect(spans, repo=_Path(__file__).resolve().parents[2])
        if regression.detected:
            lines.append("")
            lines.extend(regression.summary().splitlines())
            problems.append(
                f"success rate fell on {regression.first_bad.commit[:8]}")
    except Exception:  # noqa: BLE001 — never let this break the report
        pass
    if stats.total and stats.failed:
        share = stats.failed / stats.total
        problems.append(
            f"{stats.failed} of the last {stats.total} turns failed "
            f"({share:.0%})"
            + (f", mostly {stats.top_failure.code}" if stats.top_failure else ""))

    lines.append("")
    lines.append("Verdict: " + (
        "everything important is healthy."
        if not problems else "; ".join(problems) + "."))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: `python -m friday_core.observability.doctor`."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="friday doctor",
        description="Is FRIDAY well, and if not, where?")
    parser.add_argument("--turn", metavar="WHICH",
                        help="diagnose one turn ('last' or a trace id)")
    parser.add_argument("--voice", action="store_true",
                        help="voice pipeline stages only")
    parser.add_argument("--regression", action="store_true",
                        help="which commit did the success rate fall on?")
    parser.add_argument("--limit", type=int, default=100,
                        help="how many recent turns to summarise")
    parser.add_argument("--api", default=os.environ.get(
        "FRIDAY_API_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--model-host", default=os.environ.get(
        "OLLAMA_HOST", "http://localhost:11434"))
    parser.add_argument("--model", default=os.environ.get(
        "FRIDAY_MODEL", "gpt-oss:20b"))
    args = parser.parse_args(argv)

    if args.turn:
        if args.turn == "last":
            print(diagnose_last_turn())
        else:
            diagnosis = analyze(args.turn)
            print(diagnosis.summary())
        return 0

    if args.regression:
        from pathlib import Path as _Path

        from friday_core.observability.regression import detect
        from friday_core.observability.sink import shared_spans

        print(detect(shared_spans(), repo=_Path(__file__).resolve().parents[2]
                     ).summary())
        return 0

    if args.voice:
        spans = collector().spans()
        probes = [
            lambda: check_stage_from_traces("STT", "stt.", spans),
            lambda: check_stage_from_traces("TTS", "tts.", spans),
            lambda: check_stage_from_traces("Audio in", "audio.capture", spans),
            lambda: check_stage_from_traces("Audio out", "audio.playback", spans),
        ]
        print(report(limit=args.limit, probes=probes))
        return 0

    print(report(api_url=args.api, model_host=args.model_host,
                 model=args.model, limit=args.limit))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
