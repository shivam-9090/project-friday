"""Telling "mhm" from "no, stop".

P1.4.3 of plan.exucation.md, implementing `first.talk.md` §9 and §11.

    Acceptance: a corpus of >=40 labelled clips; backchannels interrupt <10%
    of the time, real interruptions succeed >95%.

The barge monitor triggers on ENERGY. It has no idea what was said, so
"mhm" while she is mid-sentence looks exactly like "no, stop, check docker" —
and today both cut her off dead. That is the wrong behaviour for one of them:
grunting agreement at someone is how humans signal *keep going*, and a system
that stops talking every time you do it is a system you learn to listen to in
silence.

So there are two stages, and the split is the whole design:

    energy       stop the audio, immediately. Being wrong here costs a pause.
    words        decide whether that was an interruption. Being wrong here
                 costs the answer.

Stopping playback fast is what makes her feel responsive, and it is cheap to
undo. Cancelling the generation is not — the answer is gone and has to be
produced again — so it waits for the transcript.

**The asymmetry runs the other way from the source gate.** There, ambiguity
resolved against accepting audio, because one self-echo can start a loop that
talks over the user indefinitely. Here, ambiguity resolves toward treating it
as a real interruption, because failing to stop when someone genuinely said
"no, stop" is the failure people find intolerable, while resuming after a
falsely-detected backchannel costs a short pause. The acceptance numbers say
the same thing: <10% false interruption is a target, >95% real interruption is
close to a requirement.

**A backchannel is not a turn.** It never enters conversation history, never
produces a response, and never becomes a memory. §11 is explicit about this,
and it matters here because the interruption capture is otherwise promoted
straight into the next command — which is how "mhm" gets answered.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

#: Sounds and words whose entire job is "I am still here, keep going". A
#: closed set on purpose: anything open-ended would eventually swallow a real
#: short command like "stop" or "no".
_BACKCHANNELS = frozenset({
    "mhm", "mm", "mmm", "mmhm", "hmm", "hm", "uh huh", "uhhuh", "uh-huh",
    "mm hmm", "mhmm", "aha", "ah", "oh", "ok", "okay", "kay", "k",
    "right", "sure", "yeah", "yep", "yup", "yes", "true", "i see", "isee",
    "got it", "gotcha", "cool", "nice", "good", "great", "makes sense",
    "of course", "exactly", "indeed", "fair", "fair enough", "wow", "huh",
})

#: Words that mean stop, regardless of how briefly they were said. "no" and
#: "stop" are one syllable and are the single most important thing to get
#: right — a system that ignores "stop" because it was short is unusable.
_STOP_WORDS = frozenset({
    "no", "nope", "stop", "wait", "hold", "hold on", "hang on", "cancel",
    "quiet", "shush", "shut up", "enough", "nevermind", "never mind",
    "actually", "but", "hey", "listen", "sorry", "pause", "skip", "abort",
})

_WORD = re.compile(r"[a-z']+")

#: How close a transcript must be to a known acknowledgement to count as a
#: mangled one. MEASURED, not guessed: kokoro said "yeah", "yep", "mm hmm" and
#: "i see", and faster-whisper returned "yahe", "yap", "mmtom" and "i see it"
#: — 0.67 to 0.77 similarity to the real word. No real command came within
#: 0.50 ("wait" 0.50, "louder" 0.40, "check docker" 0.25). 0.65 sits in the
#: gap with room on both sides.
#:
#: This exists because whisper is unreliable on NON-LEXICAL vocalisations:
#: "mhm" and "uh huh" are not words, so it produces the nearest thing that is.
#: 42% of backchannels were being read as interruptions against a <10% bar,
#: which is a system that stops talking every time you grunt at it.
FUZZY_MATCH = 0.65


class Interruption(str, Enum):
    #: Keep talking. This was agreement, not an instruction.
    BACKCHANNEL = "backchannel"
    #: Stop and listen.
    INTERRUPTION = "interruption"


@dataclass
class InterruptionVerdict:
    kind: Interruption
    reason: str
    confidence: float = 1.0

    @property
    def interrupts(self) -> bool:
        return self.kind is Interruption.INTERRUPTION

    @property
    def resume(self) -> bool:
        """Whether she should pick up where she was cut off."""
        return self.kind is Interruption.BACKCHANNEL

    def __str__(self) -> str:  # pragma: no cover - debugging convenience
        return f"{self.kind.value.upper()} ({self.reason})"


def normalise(text: str) -> str:
    return " ".join(_WORD.findall((text or "").lower()))


def _sounds_like_acknowledgement(words: str) -> bool:
    """Whether a mangled transcript is a near-miss of a known acknowledgement.

    Checked only for SHORT utterances, and only after the stop words have had
    their say — those transcribe perfectly (12 of 12 in the measurement) and
    are never overruled here.
    """
    import difflib

    if len(words.split()) > 3:
        return False
    return any(difflib.SequenceMatcher(None, words, known).ratio() >= FUZZY_MATCH
               for known in _BACKCHANNELS)


def is_backchannel(text: str) -> bool:
    """Whether this is purely an "I'm still listening" noise."""
    words = normalise(text)
    if not words:
        return False
    if words in _BACKCHANNELS:
        return True
    # "yeah yeah", "mhm mhm", "ok ok" — repetition of the same acknowledgement
    # is still an acknowledgement.
    parts = words.split()
    if len(parts) <= 3 and all(p in _BACKCHANNELS for p in parts):
        return True
    # "yeah ok", "right got it" — two acknowledgements running together.
    if len(parts) == 2 and " ".join(parts) in _BACKCHANNELS:
        return True
    # ...and what the recogniser made of a sound that is not a word.
    return _sounds_like_acknowledgement(words)


@dataclass
class InterruptionClassifier:
    """Decides whether a detected barge-in was really an interruption."""

    #: A clip shorter than this carried no words worth acting on. Below it,
    #: with no transcript, the safe answer is still "interruption" — see the
    #: asymmetry in the module docstring.
    min_speech_seconds: float = 0.20
    #: An utterance longer than this is a sentence, not a grunt, whatever the
    #: words look like. "yeah, but actually check docker instead" starts with
    #: two backchannel words.
    max_backchannel_words: int = 3
    #: Loud enough to be someone deliberately talking over her.
    assertive_energy_ratio: float = 3.0

    def classify(self, *, transcript: str = "", seconds: float | None = None,
                 energy_ratio: float | None = None) -> InterruptionVerdict:
        words = normalise(transcript)

        if not words:
            # Energy with no words. Could be a cough, could be the start of a
            # sentence the transcriber has not caught up with. Treated as a
            # real interruption, because failing to stop for someone who is
            # genuinely talking is the intolerable failure.
            return InterruptionVerdict(
                Interruption.INTERRUPTION,
                "speech detected but nothing transcribed", 0.5)

        parts = words.split()

        # A stop word anywhere in a short utterance ends it. "no", "wait" and
        # "stop" are one syllable and are the most important words to get
        # right; a classifier that needs three of them is useless.
        if len(parts) <= 6 and any(p in _STOP_WORDS for p in parts):
            return InterruptionVerdict(
                Interruption.INTERRUPTION,
                f"said {next(p for p in parts if p in _STOP_WORDS)!r}", 0.95)

        if len(parts) > self.max_backchannel_words:
            return InterruptionVerdict(
                Interruption.INTERRUPTION,
                f"{len(parts)} words is a sentence, not a grunt", 0.9)

        if is_backchannel(words):
            if (energy_ratio is not None
                    and energy_ratio >= self.assertive_energy_ratio):
                # "OKAY." said over the top of her is not agreement, it is a
                # request to stop. Volume carries that when the words do not.
                return InterruptionVerdict(
                    Interruption.INTERRUPTION,
                    f"acknowledgement at {energy_ratio:.1f}x — said over her", 0.8)
            if seconds is not None and seconds < self.min_speech_seconds:
                return InterruptionVerdict(
                    Interruption.BACKCHANNEL, "brief acknowledgement", 0.95)
            return InterruptionVerdict(
                Interruption.BACKCHANNEL, f"{words!r} is an acknowledgement", 0.9)

        return InterruptionVerdict(
            Interruption.INTERRUPTION, "short but not an acknowledgement", 0.7)


def from_config(cfg) -> InterruptionClassifier:
    audio = getattr(cfg, "audio", None)
    section = getattr(audio, "backchannel", None)

    def _get(name, default, cast=float):
        value = getattr(section, name, default) if section is not None else default
        try:
            return cast(value)
        except (TypeError, ValueError):
            return default

    return InterruptionClassifier(
        min_speech_seconds=_get("min_speech_seconds", 0.20),
        max_backchannel_words=_get("max_backchannel_words", 3, int),
        assertive_energy_ratio=_get("assertive_energy_ratio", 3.0),
    )
