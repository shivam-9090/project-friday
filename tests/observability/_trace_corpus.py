"""A labelled corpus of failing traces, for P0.5.1's accuracy criterion.

    Acceptance: for a corpus of >=20 recorded failing traces, the analyser's
    root cause matches hand-labelled truth in >=90% of cases.

**Honesty about what this is.** Four of these (marked `real=True`) are the
shapes of incidents that actually happened in this repository on 2026-08-09
and are reproduced from their traces. The rest are constructed from the
failure modes the taxonomy covers — plausible, and each labelled by hand with
the cause a human debugging it would name, but not observed in production.

That distinction matters: an analyser tuned only against invented cases can
look excellent and still be useless. As real failures accumulate through
Phase 0, they should be added here and the invented ones retired. The
`real=True` cases are the ones that carry weight today.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from friday_core.observability.errors import FridayError
from friday_core.observability.incidents import Incident
from friday_core.observability.spans import Span, SpanStatus


@dataclass
class Case:
    """One trace plus the cause a human would name."""

    name: str
    spans: list[Span]
    expected: FridayError
    real: bool = False
    incidents: list[Incident] = field(default_factory=list)
    note: str = ""


_counter = [0]


def _span(name, *, error=None, detail="", status=None, trace_id="tr_case",
          **attrs) -> Span:
    """One span in a synthetic trace.

    `trace_id` is a parameter because `analyze` now honours it. Six tests
    passed "tr_1" while their spans carried "tr_case" and passed anyway —
    which was the bug being validated by the tests meant to catch it.
    """
    _counter[0] += 1
    return Span(
        name=name,
        span_id=f"sp_{_counter[0]}",
        trace_id=trace_id,
        parent_span_id=None,
        start_ns=_counter[0] * 1_000_000,
        end_ns=_counter[0] * 1_000_000 + 500_000,
        status=status or (SpanStatus.ERROR if error else SpanStatus.OK),
        error=error,
        error_detail=detail,
        attributes=attrs,
    )


def _incident(error, *, detail="", evidence=(), component="") -> Incident:
    return Incident(
        incident_id="INC-test", trace_id="tr_case", primary_failure=error,
        detail=detail, evidence=list(evidence), responsible_component=component,
    )


def corpus() -> list[Case]:
    """Every case. Order is irrelevant; each is independent."""
    return [
        # ── the four that actually happened ─────────────────────────────────
        Case(
            name="reasoning preamble ate the token budget",
            real=True,
            note="Incident B. Every turn blamed Kokoro; the bug was 3 stages up.",
            spans=[
                _span("voice.turn", outcome="nothing_to_say"),
                _span("stt.transcribe", chars=24),
                _span("llm.generate", error=FridayError.LLM_004,
                      detail="num_predict=110 exhausted during reasoning preamble",
                      num_predict=110, done_reason="length"),
                _span("tts.synthesize", error=FridayError.TTS_003,
                      detail="stream produced no playable audio"),
            ],
            expected=FridayError.LLM_004,
        ),
        Case(
            name="silent turn after the batch retry was removed",
            real=True,
            note="Incident C. No span failed at all — only the invariant noticed.",
            spans=[
                _span("voice.turn", outcome="spoken",
                      had_speech_text=True, audio_delivered=False),
                _span("llm.generate", content_chars=41),
            ],
            incidents=[_incident(
                FridayError.OUT_004,
                detail="the turn produced speech text but delivered no audio",
                evidence=["had_speech_text=True", "audio_delivered=False"],
                component="backend/friday/assistant.py")],
            expected=FridayError.OUT_004,
        ),
        Case(
            name="model partially resident in VRAM",
            real=True,
            note="Incident D. Replies went from ~9s to 50s+; startup claimed "
                 "the model was resident.",
            spans=[
                _span("voice.turn", outcome="spoken"),
                _span("llm.generate", error=FridayError.LLM_005,
                      detail="58% in VRAM, 42% on CPU", vram_pct=58),
            ],
            expected=FridayError.LLM_005,
        ),
        Case(
            name="launch tool gated behind confirmation",
            real=True,
            note="Every open_app/open_url was R2, so no tool ever ran.",
            spans=[
                _span("voice.turn", outcome="spoken"),
                _span("tool.open_app", error=FridayError.KRN_001,
                      detail="blocked pending verbal confirmation", risk="R2"),
            ],
            expected=FridayError.KRN_001,
        ),

        # ── audio input ─────────────────────────────────────────────────────
        Case(
            name="microphone produced no frames",
            spans=[
                _span("voice.turn", outcome="no_audio"),
                _span("audio.capture", error=FridayError.AUD_001, frames=0),
                _span("stt.transcribe", error=FridayError.STT_001),
            ],
            expected=FridayError.AUD_001,
        ),
        Case(
            name="input device vanished mid-session",
            spans=[
                _span("voice.turn", outcome="no_audio"),
                _span("audio.capture", error=FridayError.AUD_002,
                      detail="device removed"),
            ],
            expected=FridayError.AUD_002,
        ),

        # ── VAD / echo ──────────────────────────────────────────────────────
        Case(
            name="her own voice rejected as echo",
            spans=[
                _span("voice.turn", outcome="ignored"),
                _span("vad.filter", error=FridayError.VAD_002,
                      detail="echo 0.4s ago, 92% overlap"),
            ],
            expected=FridayError.VAD_002,
        ),
        Case(
            name="whisper hallucination from near-silence",
            spans=[
                _span("voice.turn", outcome="ignored"),
                _span("stt.transcribe", chars=18),
                _span("vad.filter", error=FridayError.STT_004,
                      detail="stt bias-prompt echo"),
            ],
            expected=FridayError.STT_004,
        ),

        # ── STT ─────────────────────────────────────────────────────────────
        Case(
            name="empty transcript for real audio",
            spans=[
                _span("voice.turn", outcome="ignored"),
                _span("audio.capture", frames=16000),
                _span("stt.transcribe", error=FridayError.STT_001, chars=0),
            ],
            expected=FridayError.STT_001,
        ),
        Case(
            name="speech recognition timed out",
            spans=[
                _span("voice.turn", outcome="unknown"),
                _span("stt.transcribe", error=FridayError.STT_003,
                      detail="provider did not respond in 30s"),
                _span("llm.generate", error=FridayError.LLM_003),
            ],
            expected=FridayError.STT_003,
        ),

        # ── turn detection ──────────────────────────────────────────────────
        Case(
            name="endpoint never committed",
            spans=[
                _span("voice.turn", outcome="unknown"),
                _span("turn.detect", error=FridayError.TURN_001,
                      detail="no endpoint within 15s"),
            ],
            expected=FridayError.TURN_001,
        ),
        Case(
            name="backchannel treated as an interruption",
            spans=[
                _span("voice.turn", outcome="interrupted"),
                _span("turn.detect", error=FridayError.TURN_002,
                      detail="'mhm' cut off the reply"),
            ],
            expected=FridayError.TURN_002,
        ),

        # ── model ───────────────────────────────────────────────────────────
        Case(
            name="model timed out",
            spans=[
                _span("voice.turn", outcome="unknown"),
                _span("llm.generate", error=FridayError.LLM_001,
                      detail="no response in 300s"),
                _span("tts.synthesize", error=FridayError.TTS_003),
            ],
            expected=FridayError.LLM_001,
        ),
        Case(
            name="model returned nothing",
            spans=[
                _span("voice.turn", outcome="nothing_to_say"),
                _span("llm.generate", error=FridayError.LLM_003,
                      done_reason="stop", content_chars=0),
            ],
            expected=FridayError.LLM_003,
        ),
        Case(
            name="malformed tool call",
            spans=[
                _span("voice.turn", outcome="spoken"),
                _span("llm.generate", error=FridayError.LLM_002,
                      detail="unknown tool 'frobnicate'"),
            ],
            expected=FridayError.LLM_002,
        ),

        # ── tools ───────────────────────────────────────────────────────────
        Case(
            name="tool execution failed",
            spans=[
                _span("voice.turn", outcome="spoken"),
                _span("tool.open_app", error=FridayError.TOOL_001,
                      detail="could not open spotify: exit code 4"),
            ],
            expected=FridayError.TOOL_001,
        ),
        Case(
            name="tool timed out and did not stop",
            spans=[
                _span("voice.turn", outcome="spoken"),
                _span("tool.run_shell", error=FridayError.TOOL_005,
                      detail="240s elapsed"),
            ],
            incidents=[_incident(FridayError.TOOL_003,
                                 detail="timeout did not confirm the work stopped")],
            expected=FridayError.TOOL_005,
            note="TOOL-005 is the cause; TOOL-003 is its consequence.",
        ),
        Case(
            name="tool claimed success without evidence",
            spans=[
                _span("voice.turn", outcome="spoken"),
                _span("tool.open_url", error=FridayError.TOOL_004,
                      detail="webbrowser.open() returned False"),
            ],
            expected=FridayError.TOOL_004,
        ),

        # ── response construction ───────────────────────────────────────────
        Case(
            name="sanitiser removed all speakable content",
            spans=[
                _span("voice.turn", outcome="nothing_to_say"),
                _span("llm.generate", content_chars=180),
                _span("response.plan", error=FridayError.SPK_001,
                      detail="reply was entirely a code block"),
                _span("tts.synthesize", error=FridayError.TTS_003),
            ],
            expected=FridayError.SPK_001,
        ),

        # ── TTS ─────────────────────────────────────────────────────────────
        Case(
            name="synthesis failed outright",
            spans=[
                _span("voice.turn", outcome="silent_failure"),
                _span("llm.generate", content_chars=52),
                _span("tts.synthesize", error=FridayError.TTS_001,
                      detail="kokoro returned an empty buffer"),
            ],
            expected=FridayError.TTS_001,
        ),
        Case(
            name="first audio never arrived",
            spans=[
                _span("voice.turn", outcome="silent_failure"),
                _span("tts.synthesize", error=FridayError.TTS_002,
                      detail="no audio within 5s"),
            ],
            expected=FridayError.TTS_002,
        ),

        # ── audio output ────────────────────────────────────────────────────
        Case(
            name="bluetooth route disappeared",
            real=False,
            note="The worked example in friday-black-boc.md §4.",
            spans=[
                _span("voice.turn", outcome="silent_failure"),
                _span("llm.generate", content_chars=24),
                _span("tts.synthesize", audio_bytes=72921),
                _span("audio.playback", error=FridayError.OUT_003,
                      detail="selected device no longer present",
                      playback_started=False),
            ],
            expected=FridayError.OUT_003,
        ),
        Case(
            name="no output device at all",
            spans=[
                _span("voice.turn", outcome="silent_failure"),
                _span("audio.playback", error=FridayError.OUT_001),
            ],
            expected=FridayError.OUT_001,
        ),
        Case(
            name="playback failed after audio existed",
            spans=[
                _span("voice.turn", outcome="silent_failure"),
                _span("tts.synthesize", audio_bytes=48000),
                _span("audio.playback", error=FridayError.OUT_002,
                      detail="stream write failed"),
            ],
            expected=FridayError.OUT_002,
        ),

        # ── memory / policy ─────────────────────────────────────────────────
        Case(
            name="memory retrieval failed",
            spans=[
                _span("voice.turn", outcome="spoken"),
                _span("memory.retrieve", error=FridayError.MEM_001,
                      detail="chroma unavailable"),
            ],
            expected=FridayError.MEM_001,
        ),
        Case(
            name="action denied by policy",
            spans=[
                _span("voice.turn", outcome="spoken"),
                _span("tool.run_shell", error=FridayError.KRN_002,
                      detail="R3 requires explicit approval"),
            ],
            expected=FridayError.KRN_002,
        ),

        # ── a genuinely ambiguous one ───────────────────────────────────────
        Case(
            name="two unrelated failures at the same stage",
            note="The analyser should still name the earliest, but flag low "
                 "confidence rather than pretending to be sure.",
            spans=[
                _span("voice.turn", outcome="silent_failure"),
                _span("audio.playback", error=FridayError.OUT_001),
                _span("audio.playback", error=FridayError.OUT_003),
            ],
            expected=FridayError.OUT_001,
        ),
    ]
