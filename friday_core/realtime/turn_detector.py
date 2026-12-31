"""Semantic turn detection — deciding whether you actually finished.

P1.2.3 of plan.exucation.md, implementing `first.talk.md` §3.

    Silence does not equal end of sentence.

        "I think first we should change the..."
             [2 second pause]
        "...mobile architecture."

    Simple VAD goes: SILENCE! HE HAS FINISHED! GENERATE SOMETHING!
    And FRIDAY interrupts you like an irritating colleague.

That is today's behaviour: `silence_seconds` is a stopwatch, and a stopwatch
cannot tell a thinking pause from an ending. Making it longer only trades
interruptions for sluggishness — the two failures are the same failure.

**The signal a stopwatch does not have is the words themselves.** An utterance
ending in "the" is not finished, and you can know that without a model, an
acoustic feature, or a millisecond of extra waiting. "...we should change the"
ends on a determiner: English does not permit a sentence to stop there. Nor on
"and", "because", "to", "my", or a hesitation like "um". Meanwhile "...mobile
architecture." ends on a noun with sentence-final punctuation, which is about
as finished as text gets.

So the detector combines:

    acoustic    how long the pause has lasted
    linguistic  can this text end a sentence at all?

`first.talk.md` recommends LiveKit's audio turn detector (`v1-mini`, CPU-
capable) for the acoustic-semantic half. That plugin is NOT installed here and
its model is not cached, so rather than pretend otherwise this ships the
linguistic half — which addresses the canonical failure directly — behind a
`model` slot the LiveKit detector can occupy later without changing a call
site. When a model IS present its probability is blended in; when it is
absent the heuristic stands alone and says so.

**A hard ceiling matters as much as the cleverness.** If you genuinely trail
off mid-sentence and never finish, an "is this complete?" test says "no"
forever. `max_wait_seconds` commits anyway. Waiting indefinitely for a
grammatically complete sentence is a different, worse way to be unusable.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Protocol

# Words that cannot end an English sentence. Ending here is strong evidence
# the speaker is mid-thought — the "...we should change the" case.
_DANGLING = frozenset({
    # determiners / articles
    "the", "a", "an", "this", "that", "these", "those", "my", "your", "our",
    "his", "her", "its", "their", "some", "any", "every", "each", "another",
    # coordinating and subordinating conjunctions
    "and", "or", "but", "nor", "so", "yet", "because", "although", "though",
    "while", "whereas", "unless", "until", "since", "if", "when", "whenever",
    "where", "wherever", "whether", "than", "as",
    # prepositions
    "of", "to", "in", "on", "at", "for", "with", "from", "by", "about",
    "into", "onto", "over", "under", "between", "through", "during", "without",
    "within", "against", "toward", "towards", "upon", "across", "behind",
    # auxiliaries and modals — "we should", "it is", "i can"
    "is", "are", "was", "were", "be", "been", "being", "am",
    "do", "does", "did", "have", "has", "had",
    "will", "would", "shall", "should", "can", "could", "may", "might", "must",
    "let", "lets",
    # pronouns/quantifiers that almost always precede more
    "i", "we", "you", "he", "she", "it", "they", "there", "here",
    "more", "most", "both", "few", "several", "such", "very", "quite",
    # Hedging and degree adverbs. Measured: "the reason it keeps failing is
    # probably" and "before we do that can you just" were the last two false
    # endpoints in the corpus, and both end on one of these. A speaker who has
    # reached "probably" has not reached the thing they are hedging about.
    "just", "probably", "possibly", "perhaps", "maybe", "really", "definitely",
    "certainly", "usually", "normally", "mostly", "almost", "nearly", "kind",
    "sort", "rather", "pretty", "somewhat", "apparently", "obviously",
})

#: Hesitations. Ending on one is the clearest possible "still thinking".
_FILLERS = frozenset({
    "um", "uh", "er", "erm", "hmm", "hm", "ah", "eh", "mm", "like", "well",
    "basically", "actually", "literally", "kinda", "sorta",
})

#: Below this, incompleteness is CATEGORICAL rather than probabilistic —
#: ending on "the" or "um" is not a weak hint, it is a fact about English. A
#: confident model can shift a borderline decision (that is its value) but must
#: not overrule a categorical one, because the cost of being wrong is
#: asymmetric: interrupting someone mid-sentence derails the conversation,
#: answering 200ms later does not.
_CATEGORICAL_INCOMPLETE = 0.15

_SENTENCE_END = re.compile(r"[.!?…]\s*$")
#: A question mark is not the same evidence as a full stop, and treating them
#: alike cost a real endpoint: "what time is it?" ends on "it", which is on the
#: dangling list, so holding it back made a finished question look unfinished.
#: Nobody trails off INTO a question mark — interrogative intonation is the one
#: thing a transcriber hears reliably, and it marks a speech act rather than
#: guessing at a pause. So `?` outranks a dangling final word; `.` does not.
_QUESTION_END = re.compile(r"[?]\s*$")
_WORD = re.compile(r"[a-z0-9']+")


class CompletionModel(Protocol):
    """A model that scores end-of-turn probability from audio and/or text.

    The slot LiveKit's `v1-mini` turn detector is meant to fill. Deliberately
    minimal so swapping implementations does not touch any call site.
    """

    def completion_probability(self, transcript: str) -> float:
        """0.0 = certainly mid-thought, 1.0 = certainly finished."""


@dataclass
class TurnSignals:
    """Everything known about the utterance in progress."""

    transcript: str = ""
    #: How long the current pause has lasted. 0 while still speaking.
    silence_seconds: float = 0.0
    #: How long they have been talking in this utterance.
    speech_seconds: float = 0.0
    #: Whether VAD currently reports voice.
    vad_active: bool = False
    #: The shape of the audio so far (P1.2.5). None when nobody read it —
    #: which is most of the time on the energy path, and which must degrade to
    #: exactly the previous behaviour rather than to a guess.
    prosody: object | None = None


@dataclass
class TurnDecision:
    """Whether to commit, and — crucially — why."""

    commit: bool
    probability: float
    reason: str
    linguistic: float = 0.0
    acoustic: float = 0.0
    model: float | None = None
    #: What the contour said, or None when it was unreadable.
    prosody: float | None = None
    forced: bool = False

    def __str__(self) -> str:  # pragma: no cover - debugging convenience
        verb = "COMMIT" if self.commit else "WAIT"
        return f"{verb} p={self.probability:.2f} ({self.reason})"


def linguistic_completeness(transcript: str) -> tuple[float, str]:
    """How finished does this text look? Returns (probability, reason).

    No model, no audio, no extra waiting — just whether English permits a
    sentence to stop here.
    """
    text = (transcript or "").strip()
    if not text:
        # Nothing transcribed. Says nothing either way; let the pause decide.
        return 0.5, "no transcript yet"

    words = _WORD.findall(text.lower())
    if not words:
        return 0.5, "no words"

    # THE WORDS ARE CHECKED BEFORE THE PUNCTUATION, and that ordering is the
    # whole of this function's accuracy on real speech.
    #
    # Measured over 30 synthesised utterances through the real recogniser:
    # whisper punctuates a trailing-off sentence as though it were finished.
    # "the problem with the mobile build is that it" comes back as "...is that
    # it." and "let me think about this for a second because" as
    # "...because." With the punctuation test first, both read as complete and
    # the dangling-word test never ran — an 73% false-endpoint rate against a
    # 5% bar, and every one of them a case where she would have interrupted.
    #
    # A transcriber's full stop is a GUESS ABOUT PROSODY. "Ends on 'because'"
    # is a FACT ABOUT ENGLISH. When they disagree, the fact wins.
    last = words[-1]
    punctuated = bool(_SENTENCE_END.search(text))
    if _QUESTION_END.search(text):
        return 0.95, "ends as a question"
    if last in _FILLERS:
        return 0.05, f"ends on a hesitation ({last!r})"
    if last in _DANGLING:
        if punctuated:
            # Held back, but less hard: the punctuation is weak evidence and
            # deserves to count for something. Still under the threshold, so
            # the pause ceiling remains the thing that eventually commits.
            return 0.25, (f"ends on {last!r}, which cannot end a sentence "
                          f"(the transcriber's full stop is a guess)")
        return 0.10, f"ends on {last!r}, which cannot end a sentence"

    if punctuated:
        return 0.95, "ends with sentence-final punctuation"

    # A single word with no punctuation is usually a complete short answer
    # ("yes", "spotify", "louder") rather than an abandoned sentence.
    if len(words) == 1:
        return 0.75, "single-word utterance"

    return 0.70, "ends on a word that can close a sentence"


def acoustic_completeness(silence_seconds: float, *, soft: float,
                          hard: float) -> tuple[float, str]:
    """How finished does the PAUSE look? The signal a stopwatch already has."""
    if silence_seconds <= 0:
        return 0.0, "still speaking"
    if silence_seconds >= hard:
        return 1.0, f"paused {silence_seconds:.2f}s"
    if silence_seconds <= soft:
        return silence_seconds / max(soft, 1e-6) * 0.5, f"paused {silence_seconds:.2f}s"
    span = max(hard - soft, 1e-6)
    return 0.5 + 0.5 * (silence_seconds - soft) / span, f"paused {silence_seconds:.2f}s"


@dataclass
class TurnDetector:
    """Decides between `possible_end` and `committed`.

    Thresholds are conservative in the direction that matters: interrupting
    someone mid-sentence is far more damaging to a conversation than answering
    150ms later, so evidence of incompleteness outweighs a merely-long pause
    until the hard ceiling.
    """

    #: A pause shorter than this is never an ending on its own.
    soft_pause: float = 0.45
    #: A pause this long is an ending unless the words say otherwise.
    hard_pause: float = 1.2
    #: Commit once combined probability reaches this.
    threshold: float = 0.6
    #: Absolute ceiling. Someone who trails off mid-sentence must still get an
    #: answer — waiting forever for grammar is a worse failure than answering
    #: an unfinished thought.
    max_wait_seconds: float = 3.0
    #: How much the linguistic signal counts relative to the pause.
    linguistic_weight: float = 0.6
    #: How much the CONTOUR counts once the words and the pause have spoken.
    #: Modest on purpose: this is a coarse reading of a cheap pitch estimate,
    #: and it is right about direction far more often than it is right about
    #: anything else.
    prosody_weight: float = 0.25
    model: CompletionModel | None = None

    def decide(self, signals: TurnSignals) -> TurnDecision:
        if signals.vad_active or signals.silence_seconds <= 0:
            return TurnDecision(commit=False, probability=0.0,
                                reason="still speaking")

        ling, ling_reason = linguistic_completeness(signals.transcript)
        acou, acou_reason = acoustic_completeness(
            signals.silence_seconds, soft=self.soft_pause, hard=self.hard_pause)

        # Prosody (P1.2.5). The signal transcription destroys: falling pitch
        # with decaying energy is phrase-final, flat pitch at full volume is
        # mid-thought. Weighed exactly like the model signal below — evidence,
        # not an oracle — and it returns 0.5 whenever the audio cannot support
        # a conclusion, which is often.
        pros_p: float | None = None
        pros_reason = ""
        if signals.prosody is not None:
            try:
                from friday_core.realtime.prosody import completeness

                pros_p, pros_reason = completeness(signals.prosody)
            except Exception:  # noqa: BLE001 — never let enrichment end a turn
                pros_p = None

        model_p: float | None = None
        if self.model is not None:
            try:
                model_p = float(self.model.completion_probability(signals.transcript))
            except Exception:  # noqa: BLE001 — a model must never break a turn
                model_p = None

        weight = self.linguistic_weight
        probability = ling * weight + acou * (1 - weight)
        if pros_p is not None and pros_p != 0.5:
            # Blended, not substituted. A contour that says "mid-thought" must
            # be able to hold back a decision the stopwatch would have made,
            # and a contour that says "finished" must be able to bring one
            # forward — but neither gets to overrule the words on its own.
            probability = (1 - self.prosody_weight) * probability + \
                self.prosody_weight * pros_p

        if model_p is not None:
            # Blend rather than replace: the model is evidence, not an oracle.
            probability = 0.5 * probability + 0.5 * model_p
            if ling <= _CATEGORICAL_INCOMPLETE:
                # ...and evidence does not outvote a categorical fact. Held
                # just under the threshold rather than zeroed, so the pause
                # ceiling below still applies and a genuinely abandoned
                # sentence is not stuck forever.
                probability = min(probability, self.threshold - 1e-6)

        # The ceiling. Checked last so `forced` is visible in the decision
        # rather than hidden inside a probability that was nudged to 1.0.
        if signals.silence_seconds >= self.max_wait_seconds:
            return TurnDecision(
                commit=True, probability=max(probability, self.threshold),
                reason=f"waited {signals.silence_seconds:.2f}s — committing anyway",
                linguistic=ling, acoustic=acou, model=model_p, forced=True)

        commit = probability >= self.threshold
        reason = (f"{acou_reason}; {ling_reason}" if commit
                  else f"{ling_reason} ({acou_reason})")
        if pros_reason and pros_p is not None and pros_p != 0.5:
            reason = f"{reason}; {pros_reason}"
        return TurnDecision(commit=commit, probability=probability, reason=reason,
                            linguistic=ling, acoustic=acou, model=model_p,
                            prosody=pros_p)


def from_config(cfg, model: CompletionModel | None = None) -> TurnDetector:
    audio = getattr(cfg, "audio", None)
    turn = getattr(audio, "turn_detection", None)

    def _get(name, default):
        value = getattr(turn, name, default) if turn is not None else default
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    return TurnDetector(
        prosody_weight=_get("prosody_weight", 0.25),
        soft_pause=_get("soft_pause_seconds", 0.45),
        hard_pause=_get("hard_pause_seconds", 1.2),
        threshold=_get("commit_threshold", 0.6),
        max_wait_seconds=_get("max_wait_seconds", 3.0),
        linguistic_weight=_get("linguistic_weight", 0.6),
        model=model,
    )
