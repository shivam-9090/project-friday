"""Invariants — things that must never be true, checked automatically.

P0.4.1 and P0.4.2 of plan.exucation.md, implementing `friday-black-boc.md`
§10 and enforcing Law L1:

    Every accepted operation must terminate in verified success, explicit
    cancellation, degraded fallback, or a classified failure with a causal
    chain back to the responsible component.

**Why these check facts rather than labels.** The obvious implementation is to
trust the `outcome` attribute the voice loop sets. That would be worthless for
the failure this exists to catch. The silent-turn regression shipped precisely
because the code that was supposed to notice the problem had been removed — so
an invariant that trusts the same code to have labelled the turn honestly
would have stayed quiet too.

So the checks read independent facts (`had_speech_text`, `audio_delivered`,
`audio_bytes`, `playback_started`) and reach their own verdict. Deleting the
classification logic in the voice loop does not silence them; it trips them.

Checks run when a span closes, on the thread that closed it. They must be
cheap and must never raise into the caller — an invariant that breaks a turn
is worse than the bug it was watching for.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Callable, Iterable

from friday_core.observability.errors import FridayError
from friday_core.observability.incidents import IncidentStore, store
from friday_core.observability.spans import Span, SpanStatus, collector

# Outcomes where the turn never became a command, so nothing was ever owed to
# the user. Silence here is correct behaviour, not a failure.
NOT_ACCEPTED = frozenset({
    "no_audio",              # the listen loop idling between utterances
    "ignored",               # echo, hallucination, cooldown
    "dropped_no_wake_word",  # heard words, not addressed to her
})

# Outcomes that satisfy L1 for a turn that WAS accepted.
TERMINAL_OK = frozenset({
    "answered", "spoken",       # verified success
    "acknowledged",             # "yes?" — she did respond
    "nothing_to_say",           # nothing was owed
    "slept", "shutdown",        # explicit user command
    "interrupted",              # explicit cancellation
    "silent_failure",           # a CLASSIFIED failure; still terminal
})

ALL_KNOWN_OUTCOMES = NOT_ACCEPTED | TERMINAL_OK


@dataclass(frozen=True)
class Violation:
    """An invariant that did not hold."""

    invariant: str
    error: FridayError
    detail: str
    evidence: tuple[str, ...]
    responsible_component: str = ""
    user_impact: str = ""


# ── the invariants ──────────────────────────────────────────────────────────

def turn_reaches_a_terminal_state(span: Span) -> Violation | None:
    """INV-001 — no turn may end unclassified.

    An outcome that is missing or unrecognised means a code path returned
    without saying what happened. That is the shape of every "I said something
    and nothing happened" report: not an error anyone logged, just an absence.
    """
    if span.name != "voice.turn":
        return None
    outcome = span.attributes.get("outcome")
    if outcome in ALL_KNOWN_OUTCOMES:
        return None
    return Violation(
        invariant="INV-001",
        error=FridayError.GEN_001,
        detail=f"turn ended with outcome={outcome!r}",
        evidence=(f"outcome={outcome!r}", f"status={span.status}"),
        responsible_component="backend/friday/assistant.py",
        user_impact="a turn ended without any recorded resolution",
    )


def speech_text_implies_audio(span: Span) -> Violation | None:
    """INV-002 — if there was something to say, it must have been said.

    THE Incident C invariant. Everything upstream succeeded, the reply existed,
    and the user heard nothing — because removing a bogus TTS error also
    removed the only thing that triggered the batch retry that actually speaks.

    Deliberately derived from `had_speech_text` / `audio_delivered`, which are
    facts recorded by the speech leg, NOT from `outcome`. If the classification
    that sets outcome="silent_failure" is deleted, this still fires.

    Cancellation is exempt: a barge-in is meant to cut speech off.
    """
    if span.name != "voice.turn":
        return None
    attrs = span.attributes
    if attrs.get("outcome") == "interrupted" or span.status == SpanStatus.CANCELLED:
        return None
    if not attrs.get("had_speech_text"):
        return None
    if attrs.get("audio_delivered"):
        return None
    return Violation(
        invariant="INV-002",
        error=FridayError.OUT_004,
        detail="the turn produced speech text but delivered no audio",
        evidence=(
            "had_speech_text=True",
            f"audio_delivered={attrs.get('audio_delivered')!r}",
            f"outcome={attrs.get('outcome')!r}",
        ),
        responsible_component="backend/friday/assistant.py",
        user_impact="the user was answered on screen but heard nothing",
    )


def tts_success_implies_audio_bytes(span: Span) -> Violation | None:
    """INV-003 — a successful synthesis that produced no bytes is not success.

    `friday-black-boc.md` §10: TTS_SUCCESS requires audio_bytes > 0.
    """
    if not span.name.startswith("tts."):
        return None
    if span.status != SpanStatus.OK:
        return None
    if "audio_bytes" not in span.attributes:
        return None                      # not claimed, nothing to check
    if span.attributes["audio_bytes"] > 0:
        return None
    return Violation(
        invariant="INV-003",
        error=FridayError.TTS_001,
        detail="synthesis reported success with zero audio bytes",
        evidence=(f"span={span.name}", "audio_bytes=0", "status=ok"),
        responsible_component="backend/friday/tts.py",
        user_impact="silence reported as successful speech",
    )


def playback_success_requires_start_and_finish(span: Span) -> Violation | None:
    """INV-004 — playback that never started cannot have succeeded.

    `friday-black-boc.md` §10: PLAYBACK_SUCCESS requires started AND finished.
    """
    if "playback" not in span.name:
        return None
    if span.status != SpanStatus.OK:
        return None
    attrs = span.attributes
    if "playback_started" not in attrs and "playback_finished" not in attrs:
        return None
    if attrs.get("playback_started") and attrs.get("playback_finished"):
        return None
    return Violation(
        invariant="INV-004",
        error=FridayError.OUT_002,
        detail="playback reported success without both start and finish",
        evidence=(
            f"playback_started={attrs.get('playback_started')!r}",
            f"playback_finished={attrs.get('playback_finished')!r}",
        ),
        responsible_component="backend/friday/audio.py",
        user_impact="playback claimed success it cannot demonstrate",
    )


def tool_timeout_implies_execution_stopped(span: Span) -> Violation | None:
    """INV-005 — a timeout must mean the work actually stopped.

    `friday-black-boc.md` §10 calls this out specifically: a timeout that
    reports failure while the underlying work secretly continues is worse than
    a hang, because the system then acts on a false belief about the world.
    """
    if not span.name.startswith("tool."):
        return None
    if span.error is not FridayError.TOOL_005:
        return None
    if span.attributes.get("execution_stopped"):
        return None
    return Violation(
        invariant="INV-005",
        error=FridayError.TOOL_003,
        detail="a tool timed out without confirming the work stopped",
        evidence=(
            f"span={span.name}",
            f"execution_stopped={span.attributes.get('execution_stopped')!r}",
        ),
        responsible_component="friday_core/kernel/executor.py",
        user_impact="a cancelled action may still be running",
    )


INVARIANTS: tuple[Callable[[Span], "Violation | None"], ...] = (
    turn_reaches_a_terminal_state,
    speech_text_implies_audio,
    tts_success_implies_audio_bytes,
    playback_success_requires_start_and_finish,
    tool_timeout_implies_execution_stopped,
)


# ── the checker ─────────────────────────────────────────────────────────────

class InvariantChecker:
    """Runs invariants as spans close and raises incidents for violations."""

    def __init__(self, incidents: IncidentStore | None = None,
                 invariants: Iterable[Callable[[Span], "Violation | None"]] | None = None):
        self._incidents = incidents if incidents is not None else store()
        self._invariants = tuple(invariants) if invariants is not None else INVARIANTS
        self._violations: list[Violation] = []
        self._lock = threading.Lock()
        self._installed = False

    def check(self, span: Span) -> list[Violation]:
        """Evaluate every invariant against one span.

        Never raises. An invariant that throws is itself a defect, but it must
        not take down the turn it was watching — that would make the safety
        net the most dangerous component in the system.
        """
        found: list[Violation] = []
        for invariant in self._invariants:
            try:
                violation = invariant(span)
            except Exception:  # noqa: BLE001
                continue
            if violation is None:
                continue
            found.append(violation)
            self._incidents.raise_incident(
                violation.error,
                trace_id=span.trace_id,
                detail=violation.detail,
                evidence=list(violation.evidence),
                responsible_component=violation.responsible_component,
                user_impact=violation.user_impact,
                invariant=violation.invariant,
                span=span.name,
            )
        if found:
            with self._lock:
                self._violations.extend(found)
        return found

    def install(self) -> None:
        """Subscribe to the span collector so checks run automatically."""
        if self._installed:
            return
        collector().subscribe(self.check)
        self._installed = True

    def violations(self) -> list[Violation]:
        with self._lock:
            return list(self._violations)

    def clear(self) -> None:
        with self._lock:
            self._violations.clear()


_CHECKER = InvariantChecker()


def checker() -> InvariantChecker:
    return _CHECKER


def install() -> None:
    """Turn on automatic invariant checking for this process."""
    _CHECKER.install()
