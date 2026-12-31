"""Error taxonomy — every failure has a code, an owner, and a meaning.

P0.2.1 of plan.exucation.md, implementing `friday-black-boc.md` §4.

The rule this replaces is "never log `ERROR: something failed`". A classified
code turns "Friday did not speak" into "OUT-003, Bluetooth output route
disappeared, responsible component AudioRouteController" — which is a bug
report you can act on rather than an invitation to go reading logs.

Each code carries three things beyond its identifier:

  * `description` — what actually happened, in one line
  * `component`   — where to look first. Wrong-but-specific beats vague:
                    a named starting point that turns out to be innocent still
                    saves more time than "somewhere in the voice pipeline".
  * `user_visible`— whether this is something the user experienced (silence,
                    a wrong answer) or an internal condition they never saw.
                    Drives whether an incident is worth surfacing.

`stage` groups codes by pipeline position, which is what the causal analyser
(P0.5.1) uses to decide which failure is the ROOT cause when several fire at
once: the earliest stage wins, because later failures are usually consequences.
That ordering is the thing that would have prevented blaming Kokoro for an
empty-reply bug three layers upstream.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Stage(int, Enum):
    """Pipeline position, ordered. Lower runs earlier.

    Used for root-cause selection: given failures at several stages in one
    turn, the earliest is the cause and the rest are fallout.
    """

    AUDIO_IN = 10
    VAD = 20
    TURN = 30
    STT = 40
    RUNTIME = 50
    MEMORY = 55
    LLM = 60
    KERNEL = 65
    TOOL = 70
    RESPONSE = 80
    TTS = 90
    AUDIO_OUT = 100


@dataclass(frozen=True)
class ErrorSpec:
    code: str
    description: str
    component: str
    stage: Stage
    user_visible: bool


class FridayError(Enum):
    """The taxonomy. Codes are stable identifiers — they appear in incident
    records, dashboards and bug reports, so they are never renumbered.

    The enum VALUE is an ErrorSpec; the fields are re-exposed as properties so
    call sites read `FridayError.OUT_003.component` rather than
    `.value.component`. (A frozen dataclass cannot be used as an Enum mixin
    directly — it does not set `_value_` in `__new__`.)
    """

    # ── audio input ─────────────────────────────────────────────────────────
    AUD_001 = ErrorSpec(
        "AUD-001", "Microphone produced no frames",
        "backend/friday/audio.py", Stage.AUDIO_IN, True)
    AUD_002 = ErrorSpec(
        "AUD-002", "Input device disappeared mid-session",
        "backend/friday/audio.py", Stage.AUDIO_IN, True)
    AUD_003 = ErrorSpec(
        "AUD-003", "Captured audio was shorter than the minimum utterance",
        "backend/friday/audio.py", Stage.AUDIO_IN, False)

    # ── voice activity / echo ───────────────────────────────────────────────
    VAD_001 = ErrorSpec(
        "VAD-001", "Speech was expected but never detected",
        "backend/friday/audio.py", Stage.VAD, True)
    VAD_002 = ErrorSpec(
        "VAD-002", "Utterance rejected as FRIDAY's own voice (echo)",
        "backend/friday/assistant.py", Stage.VAD, True)
    VAD_003 = ErrorSpec(
        "VAD-003", "Barge-in monitor triggered on non-speech noise",
        "backend/friday/audio.py", Stage.VAD, True)

    # ── turn detection ──────────────────────────────────────────────────────
    TURN_001 = ErrorSpec(
        "TURN-001", "Endpoint detection timed out without committing a turn",
        "friday_core/realtime/turn_detector.py", Stage.TURN, True)
    TURN_002 = ErrorSpec(
        "TURN-002", "A backchannel was treated as a real interruption",
        "friday_core/realtime/interruption.py", Stage.TURN, True)
    TURN_003 = ErrorSpec(
        "TURN-003", "Turn committed while the user was still speaking",
        "friday_core/realtime/turn_detector.py", Stage.TURN, True)

    # ── speech to text ──────────────────────────────────────────────────────
    STT_001 = ErrorSpec(
        "STT-001", "Transcript was empty for audio containing speech",
        "backend/friday/stt.py", Stage.STT, True)
    STT_002 = ErrorSpec(
        "STT-002", "Transcript confidence below the usable threshold",
        "backend/friday/stt.py", Stage.STT, False)
    STT_003 = ErrorSpec(
        "STT-003", "Speech recognition provider timed out",
        "backend/friday/stt.py", Stage.STT, True)
    STT_004 = ErrorSpec(
        "STT-004", "Transcript was a known hallucination from near-silence",
        "backend/friday/stt.py", Stage.STT, False)

    # ── runtime / memory ────────────────────────────────────────────────────
    RUN_001 = ErrorSpec(
        "RUN-001", "Conversation session was missing or expired",
        "friday_core/realtime/session.py", Stage.RUNTIME, True)
    MEM_001 = ErrorSpec(
        "MEM-001", "Memory retrieval failed; the turn ran without context",
        "backend/friday/memory.py", Stage.MEMORY, False)
    MEM_002 = ErrorSpec(
        "MEM-002", "Retrieved memory was rejected by the provenance firewall",
        "friday_core/epistemics/authority.py", Stage.MEMORY, False)

    # ── the model ───────────────────────────────────────────────────────────
    LLM_001 = ErrorSpec(
        "LLM-001", "Model request timed out",
        "backend/friday/brain.py", Stage.LLM, True)
    LLM_002 = ErrorSpec(
        "LLM-002", "Model emitted a malformed or unknown tool call",
        "backend/friday/brain.py", Stage.LLM, False)
    LLM_003 = ErrorSpec(
        "LLM-003", "Model returned no content at all",
        "backend/friday/brain.py", Stage.LLM, True)
    # The Incident B/C root cause. Distinct from LLM-003 on purpose: a
    # reasoning model spending its entire num_predict budget before emitting
    # any content is a BUDGET bug with a specific fix (retry uncapped), not a
    # model that chose to stay silent. Conflating them sent debugging at the
    # TTS engine for hours.
    LLM_004 = ErrorSpec(
        "LLM-004", "Token budget was exhausted by the reasoning preamble "
                   "before any content token was produced",
        "backend/friday/brain.py", Stage.LLM, True)
    LLM_005 = ErrorSpec(
        "LLM-005", "Model is only partially resident in VRAM; replies are "
                   "several times slower than normal",
        "backend/friday/brain.py", Stage.LLM, True)

    # ── kernel / policy ─────────────────────────────────────────────────────
    KRN_001 = ErrorSpec(
        "KRN-001", "Action blocked by policy pending confirmation",
        "friday_core/kernel/policy.py", Stage.KERNEL, True)
    KRN_002 = ErrorSpec(
        "KRN-002", "Action denied by policy",
        "friday_core/kernel/policy.py", Stage.KERNEL, True)
    KRN_003 = ErrorSpec(
        "KRN-003", "Initiative budget exhausted; autonomous action refused",
        "friday_core/life/budget.py", Stage.KERNEL, False)

    # ── tools ───────────────────────────────────────────────────────────────
    TOOL_001 = ErrorSpec(
        "TOOL-001", "Tool execution failed",
        "backend/friday/tools.py", Stage.TOOL, True)
    TOOL_002 = ErrorSpec(
        "TOOL-002", "Tool loop broken after repeated identical or failing calls",
        "backend/friday/brain.py", Stage.TOOL, False)
    TOOL_003 = ErrorSpec(
        "TOOL-003", "Tool cancellation did not stop the underlying work",
        "friday_core/kernel/executor.py", Stage.TOOL, False)
    TOOL_004 = ErrorSpec(
        "TOOL-004", "Tool reported success without verified evidence",
        "backend/friday/launch.py", Stage.TOOL, True)
    TOOL_005 = ErrorSpec(
        "TOOL-005", "Tool timed out",
        "backend/friday/tools.py", Stage.TOOL, True)

    # ── response construction ───────────────────────────────────────────────
    SPK_001 = ErrorSpec(
        "SPK-001", "Speech text was empty after sanitisation",
        "friday_core/turn.py", Stage.RESPONSE, True)
    SPK_002 = ErrorSpec(
        "SPK-002", "Reply was truncated mid-sentence by the token cap",
        "backend/friday/brain.py", Stage.RESPONSE, True)

    # ── text to speech ──────────────────────────────────────────────────────
    TTS_001 = ErrorSpec(
        "TTS-001", "Speech synthesis failed",
        "backend/friday/tts.py", Stage.TTS, True)
    TTS_002 = ErrorSpec(
        "TTS-002", "First audio chunk did not arrive within the deadline",
        "backend/friday/tts.py", Stage.TTS, True)
    TTS_003 = ErrorSpec(
        "TTS-003", "Synthesis produced fewer phrases than were fed",
        "backend/friday/tts.py", Stage.TTS, True)

    # ── audio output ────────────────────────────────────────────────────────
    OUT_001 = ErrorSpec(
        "OUT-001", "Output device missing",
        "backend/friday/audio.py", Stage.AUDIO_OUT, True)
    OUT_002 = ErrorSpec(
        "OUT-002", "Playback failed after audio was produced",
        "backend/friday/audio.py", Stage.AUDIO_OUT, True)
    OUT_003 = ErrorSpec(
        "OUT-003", "Bluetooth output route disappeared",
        "mobile/.../BluetoothAudioController.kt", Stage.AUDIO_OUT, True)
    # The Incident C class: everything upstream succeeded and the user still
    # heard nothing. Without a code of its own this failure has no name, which
    # is precisely how it shipped unnoticed.
    OUT_004 = ErrorSpec(
        "OUT-004", "Turn produced speech text but no audio was ever delivered",
        "backend/friday/assistant.py", Stage.AUDIO_OUT, True)

    # ── the catch-all, deliberately last ────────────────────────────────────
    GEN_001 = ErrorSpec(
        "GEN-001", "Unclassified failure",
        "unknown", Stage.RUNTIME, False)

    # ── ergonomics ──────────────────────────────────────────────────────────
    @property
    def code(self) -> str:
        return self.value.code

    @property
    def description(self) -> str:
        return self.value.description

    @property
    def component(self) -> str:
        return self.value.component

    @property
    def stage(self) -> Stage:
        return self.value.stage

    @property
    def user_visible(self) -> bool:
        return self.value.user_visible

    def __str__(self) -> str:
        return self.code

    @classmethod
    def by_code(cls, code: str) -> "FridayError":
        """Look up by wire code ("OUT-003"). Unknown codes become GEN-001
        rather than raising: a newer process must be able to send an incident
        to an older one without taking it down."""
        for member in cls:
            if member.code == code:
                return member
        return cls.GEN_001


class FridayFailure(Exception):
    """An exception that already knows what it is.

    Carries the code so the failure survives being caught, logged and
    re-raised without decaying into a bare string somewhere in the middle.
    """

    def __init__(self, error: FridayError, detail: str = "", **context):
        self.error = error
        self.detail = detail
        self.context = context
        message = f"{error.code}: {error.description}"
        if detail:
            message = f"{message} — {detail}"
        super().__init__(message)


def root_cause(errors) -> "FridayError | None":
    """The earliest-stage failure among several — the one to fix.

    Later failures in a turn are usually consequences of earlier ones. An
    empty reply (LLM) causes an unfed stream (TTS) causes no audio (OUT); the
    bug is at the LLM. Reporting the last failure, which is what reading a log
    tail naturally does, points at the wrong component every time.
    """
    candidates = [e for e in errors if isinstance(e, FridayError)]
    if not candidates:
        return None
    return min(candidates, key=lambda e: (e.stage.value, e.code))
