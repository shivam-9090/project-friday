"""Causal analysis — deciding what actually broke, deterministically.

P0.5.1 of plan.exucation.md, enforcing Law L2:

    Evidence may be summarised, never manufactured. The analyser produces root
    causes; the LLM converts them to English. The LLM never invents a cause.

So there is no model anywhere in this file. Given a trace, it produces a
`Diagnosis` — primary failure, evidence, responsible component, confidence —
from rules over span status and stage ordering.

**The core rule: the earliest stage wins.** A failure late in a turn is
usually a consequence of one earlier. The canonical example, which cost real
hours:

    llm.generate    LLM-004  budget exhausted during reasoning   <- the bug
    tts.synthesize  TTS-003  stream was never fed                <- consequence
    audio.playback  OUT-004  nothing played                      <- consequence

Reading a log tail surfaces OUT-004 and sends you to the audio layer. The bug
is three stages upstream. Ordering by stage is what turns that around.

**Confidence is not decoration.** It tells you how much to trust the verdict:
a lone classified failure is near-certain; several unrelated failures at the
same stage are genuinely ambiguous and say so; an unclassified failure admits
it only knows *where*, not *what*. A confident wrong answer is worse than an
uncertain right one — that was the lesson of diagnosing "no tool was called"
from an incomplete log.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from friday_core.observability.errors import FridayError, Stage
from friday_core.observability.incidents import Incident, store as incident_store
from friday_core.observability.spans import Span, SpanStatus, collector

# Failures that are ordinarily CAUSED by another failure upstream. Used to tell
# a coherent cascade (high confidence — one bug, several symptoms) from several
# independent problems (lower confidence — say so rather than guess).
CONSEQUENCES: dict[FridayError, frozenset[FridayError]] = {
    FridayError.LLM_004: frozenset({
        FridayError.SPK_001, FridayError.TTS_003, FridayError.TTS_002,
        FridayError.OUT_004,
    }),
    FridayError.LLM_003: frozenset({
        FridayError.SPK_001, FridayError.TTS_003, FridayError.OUT_004,
    }),
    FridayError.LLM_001: frozenset({FridayError.SPK_001, FridayError.OUT_004}),
    FridayError.SPK_001: frozenset({
        FridayError.TTS_003, FridayError.TTS_002, FridayError.OUT_004,
    }),
    FridayError.TTS_001: frozenset({
        FridayError.OUT_002, FridayError.OUT_004, FridayError.TTS_002,
    }),
    FridayError.TTS_003: frozenset({FridayError.OUT_004}),
    FridayError.TTS_002: frozenset({FridayError.OUT_004}),
    FridayError.OUT_001: frozenset({FridayError.OUT_002, FridayError.OUT_004}),
    FridayError.OUT_003: frozenset({FridayError.OUT_002, FridayError.OUT_004}),
    FridayError.OUT_002: frozenset({FridayError.OUT_004}),
    FridayError.AUD_001: frozenset({
        FridayError.STT_001, FridayError.VAD_001, FridayError.TURN_001,
    }),
    FridayError.AUD_002: frozenset({
        FridayError.STT_001, FridayError.VAD_001, FridayError.AUD_001,
    }),
    FridayError.STT_001: frozenset({FridayError.LLM_003}),
    FridayError.STT_003: frozenset({FridayError.STT_001, FridayError.LLM_003}),
    FridayError.KRN_001: frozenset({FridayError.TOOL_001}),
    FridayError.TOOL_005: frozenset({FridayError.TOOL_003, FridayError.TOOL_001}),
    FridayError.LLM_005: frozenset({FridayError.LLM_001, FridayError.TTS_002}),
}

# Plain-language impact per failure, so an explanation can say what the user
# EXPERIENCED rather than only what the system did.
USER_IMPACT: dict[FridayError, str] = {
    FridayError.AUD_001: "your voice never reached me",
    FridayError.AUD_002: "the microphone disappeared mid-sentence",
    FridayError.VAD_001: "I did not detect that you were speaking",
    FridayError.VAD_002: "I mistook your voice for my own and ignored it",
    FridayError.VAD_003: "I stopped talking because a noise sounded like you",
    FridayError.TURN_002: "I stopped because I took a small sound for an interruption",
    FridayError.TURN_003: "I started answering before you had finished",
    FridayError.RUN_001: "I lost track of our conversation",
    FridayError.SPK_002: "my answer was cut off mid-sentence",
    FridayError.STT_001: "I heard audio but could not make out any words",
    FridayError.STT_003: "speech recognition did not finish in time",
    FridayError.STT_004: "I discarded what I heard as a mis-transcription",
    FridayError.TURN_001: "I never decided you had finished speaking",
    FridayError.LLM_001: "I took too long to think and gave up",
    FridayError.LLM_003: "I could not come up with anything to say",
    FridayError.LLM_004: "I ran out of room to answer before I said anything",
    FridayError.LLM_005: "I am running mostly on CPU, so everything is slow",
    FridayError.KRN_001: "I needed your go-ahead first",
    FridayError.KRN_002: "that action is not permitted",
    FridayError.TOOL_001: "the action I tried did not work",
    FridayError.TOOL_003: "I could not confirm the action actually stopped",
    FridayError.TOOL_004: "I claimed that worked without checking",
    FridayError.TOOL_005: "the action took too long",
    FridayError.SPK_001: "I had nothing left to say after cleaning up my reply",
    FridayError.TTS_001: "my voice failed to synthesise",
    FridayError.TTS_002: "my voice did not start in time",
    FridayError.TTS_003: "part of my reply was never turned into speech",
    FridayError.OUT_001: "there was no working speaker to play through",
    FridayError.OUT_002: "the audio existed but never played",
    FridayError.OUT_003: "the Bluetooth output disappeared",
    FridayError.OUT_004: "you were answered on screen but heard nothing",
}


@dataclass
class Diagnosis:
    """What broke, why we think so, and how sure we are."""

    trace_id: str
    failed: bool
    primary_failure: FridayError | None = None
    detail: str = ""
    evidence: list[str] = field(default_factory=list)
    responsible_component: str = ""
    confidence: float = 1.0
    cascade: list[FridayError] = field(default_factory=list)
    user_impact: str = ""
    stage: Stage | None = None
    outcome: str = ""
    total_ms: float = 0.0
    ambiguous: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "failed": self.failed,
            "code": self.primary_failure.code if self.primary_failure else None,
            "description": (
                self.primary_failure.description if self.primary_failure else ""),
            "detail": self.detail,
            "evidence": list(self.evidence),
            "responsible_component": self.responsible_component,
            "confidence": round(self.confidence, 3),
            "cascade": [e.code for e in self.cascade],
            "user_impact": self.user_impact,
            "outcome": self.outcome,
            "total_ms": round(self.total_ms, 1),
            "ambiguous": self.ambiguous,
        }

    def summary(self) -> str:
        """One line. What `friday doctor` prints."""
        if not self.failed:
            return f"{self.trace_id}: completed normally ({self.total_ms:.0f}ms)"
        return (f"{self.trace_id}: {self.primary_failure.code} "
                f"{self.primary_failure.description} "
                f"[{self.responsible_component}] confidence={self.confidence:.2f}")


def _failures_from_spans(spans: list[Span]) -> list[tuple[FridayError, Span]]:
    return [(s.error, s) for s in spans
            if s.status == SpanStatus.ERROR and s.error is not None]


def _failures_from_incidents(incidents: list[Incident]) -> list[tuple[FridayError, Incident]]:
    return [(i.primary_failure, i) for i in incidents]


def analyze(trace_id: str, *, spans: list[Span] | None = None,
            incidents: list[Incident] | None = None) -> Diagnosis:
    """Diagnose one trace. No model involved — see L2.

    Reads BOTH span errors and invariant-raised incidents, because the two
    catch different things: a span error is a component reporting its own
    failure, while an incident is an invariant noticing a failure nobody
    reported. The silent-turn regression produced only the latter.
    """
    # Filtered by trace_id EVEN WHEN THE CALLER SUPPLIES THE SPANS. Without
    # this, `analyze(trace_id, spans=everything)` silently diagnosed the whole
    # collection as one turn and returned the earliest failure in it — so
    # every question "why did THIS turn fail" got the answer for the first
    # failure ever recorded.
    #
    # Latent rather than live: all four production callers filter first, which
    # is the tell. A function whose primary argument only works if every
    # caller remembers to compensate for it is a trap, and the fifth caller —
    # a measurement harness written the obvious way — fell in immediately.
    spans = list(spans if spans is not None else collector().spans(trace_id))
    # A span carrying a DIFFERENT trace is not this turn's. One carrying no
    # trace at all belongs to whatever it was handed to — several call sites
    # and tests build spans directly without one, and dropping those would
    # turn a filter into a silent data loss.
    if trace_id:
        spans = [s for s in spans
                 if not getattr(s, "trace_id", "") or s.trace_id == trace_id]
    incidents = list(
        incidents if incidents is not None else incident_store().all(trace_id))
    if trace_id:
        incidents = [i for i in incidents
                     if not getattr(i, "trace_id", "") or i.trace_id == trace_id]

    turn = next((s for s in spans if s.name == "voice.turn"), None)
    outcome = str(turn.attributes.get("outcome", "")) if turn else ""
    total_ms = 0.0
    if spans:
        start = min(s.start_ns for s in spans)
        end = max(s.end_ns or s.start_ns for s in spans)
        total_ms = (end - start) / 1e6

    span_failures = _failures_from_spans(spans)
    incident_failures = _failures_from_incidents(incidents)

    if not span_failures and not incident_failures:
        return Diagnosis(trace_id=trace_id, failed=False, outcome=outcome,
                         total_ms=total_ms, confidence=1.0)

    combined: list[tuple[FridayError, Any]] = span_failures + incident_failures
    present = {error for error, _ in combined}

    def _explained_by_another(error: FridayError) -> bool:
        """Is this failure already accounted for by something else that
        happened? A failure another present failure explains cannot be the
        root cause of the turn — it is a symptom of it.

        Stage ordering alone does not settle this, because cause and effect
        can share a stage: a tool TIMEOUT (TOOL-005) and the cancellation that
        then failed to stop the work (TOOL-003) are both TOOL-stage, and
        alphabetical order picks the symptom. Causality decides it instead.
        """
        return any(error in CONSEQUENCES.get(other, frozenset())
                   for other in present if other is not error)

    # Earliest stage first; within a stage, an unexplained failure outranks a
    # symptom, and a classified failure outranks GEN-001.
    combined.sort(key=lambda pair: (
        _explained_by_another(pair[0]),
        pair[0].stage.value,
        pair[0] is FridayError.GEN_001,
        pair[0].code,
    ))

    primary, source = combined[0]
    cascade = [error for error, _ in combined]

    # ── evidence ────────────────────────────────────────────────────────────
    evidence: list[str] = []
    if isinstance(source, Span):
        evidence.append(f"span={source.name}")
        if source.error_detail:
            evidence.append(f"detail={source.error_detail}")
        for key, value in list(source.attributes.items())[:6]:
            evidence.append(f"{key}={value!r}")
        component = source.component or primary.component
        module = source.module
        function = source.function
    else:  # an Incident
        evidence.extend(source.evidence)
        if source.detail:
            evidence.append(f"detail={source.detail}")
        component = source.responsible_component or primary.component
        module = function = ""
    if outcome:
        evidence.append(f"turn_outcome={outcome!r}")
    for error, _ in combined[1:]:
        evidence.append(f"downstream={error.code}")

    # ── confidence ──────────────────────────────────────────────────────────
    others = [error for error, _ in combined[1:]]
    unexplained = [e for e in others if e not in CONSEQUENCES.get(primary, frozenset())]
    same_stage = [e for e in others if e.stage == primary.stage and e is not primary]

    if primary is FridayError.GEN_001:
        # We know where, not what. Saying so is the honest answer.
        confidence = 0.50
    elif not others:
        confidence = 0.99
    elif not unexplained:
        # A clean cascade: one bug, several symptoms, all accounted for.
        confidence = 0.95
    elif same_stage:
        # Genuinely ambiguous — two unrelated things broke at the same point.
        confidence = 0.60
    else:
        confidence = 0.75

    ambiguous = confidence < 0.7

    detail = ""
    if isinstance(source, Span):
        detail = source.error_detail
    elif source.detail:
        detail = source.detail
    if module and function:
        component = f"{component} ({module}.{function})"

    return Diagnosis(
        trace_id=trace_id,
        failed=True,
        primary_failure=primary,
        detail=detail,
        evidence=evidence,
        responsible_component=component,
        confidence=confidence,
        cascade=cascade,
        user_impact=USER_IMPACT.get(primary, primary.description),
        stage=primary.stage,
        outcome=outcome,
        total_ms=total_ms,
        ambiguous=ambiguous,
    )


def analyze_latest() -> Diagnosis | None:
    """Diagnose the most recent turn, literally. `friday doctor --turn last`."""
    spans = collector().spans()
    if not spans:
        return None
    turns = [s for s in spans if s.name == "voice.turn"]
    trace_id = (max(turns, key=lambda s: s.start_ns).trace_id
                if turns else max(spans, key=lambda s: s.start_ns).trace_id)
    return analyze(trace_id)


def analyze_last_failure(window: int = 10) -> Diagnosis | None:
    """The most recent turn that actually FAILED — what "Friday, why didn't
    that work?" means.

    Not the same as the last turn. Asking the question is itself preceded by
    whatever the microphone picked up, and an intervening ignored utterance
    (an echo, a noise, a dropped wake word) would otherwise answer a question
    about a failure with "that one went through normally" — technically true
    and completely useless.

    Falls back to the last turn when nothing in the window failed, so the
    honest "nothing actually broke" answer is still reachable.
    """
    spans = collector().spans()
    if not spans:
        return None
    turns = sorted([s for s in spans if s.name == "voice.turn"],
                   key=lambda s: s.start_ns, reverse=True)[:window]
    for turn in turns:
        diagnosis = analyze(turn.trace_id)
        if diagnosis.failed:
            return diagnosis
    return analyze_latest()
