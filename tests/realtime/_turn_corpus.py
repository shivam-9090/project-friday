"""Labelled utterances for the turn-detector accuracy criterion (P1.2.3).

    Acceptance: the canonical case does not trigger a response at the pause.
    Measured over a recorded set of >=30 such utterances, false-endpoint rate
    <5%.

Each case is a moment: what has been transcribed so far, how long the current
pause has lasted, and whether a human would say the speaker has finished.

**What these are.** Text plus a pause duration, not recorded audio — the
detector under test consumes exactly that, so the corpus matches its inputs.
Real recordings would additionally exercise VAD and STT, which are separately
tested; mixing them in would mean a failure here could be any of three
components.

The two error types are not symmetric, and the corpus is weighted to say so.
Cutting someone off mid-sentence derails the conversation and is remembered.
Answering 200ms later than strictly necessary is not. So false endpoints —
committing while the speaker is still going — are the failure being measured.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Utterance:
    name: str
    transcript: str
    silence: float
    #: True when a human would say the speaker has finished.
    finished: bool
    note: str = ""


def corpus() -> list[Utterance]:
    return [
        # ── THE canonical case, at several pause lengths ────────────────────
        Utterance("canonical, 0.6s", "i think first we should change the", 0.6,
                  False, "first.talk.md §3 — the pause that VAD misreads"),
        Utterance("canonical, 1.0s", "i think first we should change the", 1.0,
                  False, "still dangling on a determiner"),
        Utterance("canonical, 2.0s", "i think first we should change the", 2.0,
                  False, "two full seconds and still not a sentence"),
        Utterance("canonical, resumed", "i think first we should change the "
                  "mobile architecture.", 0.7, True, "they finished"),

        # ── dangling on a conjunction ───────────────────────────────────────
        Utterance("trailing and", "check the backend and", 0.8, False),
        Utterance("trailing but", "that worked but", 0.9, False),
        Utterance("trailing because", "it failed because", 1.0, False),
        Utterance("trailing so", "redis was down so", 0.7, False),
        Utterance("trailing if", "restart it if", 0.8, False),

        # ── dangling on a preposition ───────────────────────────────────────
        Utterance("trailing to", "i need you to", 0.9, False),
        Utterance("trailing of", "show me the status of", 0.8, False),
        Utterance("trailing with", "open the file with", 0.7, False),
        Utterance("trailing for", "search the logs for", 1.0, False),

        # ── dangling on an auxiliary ────────────────────────────────────────
        Utterance("trailing should", "i think we should", 0.9, False),
        Utterance("trailing is", "the problem is", 1.0, False),
        Utterance("trailing can", "check whether it can", 0.8, False),
        Utterance("trailing have", "the containers have", 0.7, False),

        # ── hesitation ──────────────────────────────────────────────────────
        Utterance("trailing um", "so the thing is um", 0.9, False),
        Utterance("trailing uh", "can you check uh", 0.8, False),
        Utterance("trailing like", "it was kind of like", 0.7, False),
        Utterance("trailing well", "i mean well", 0.8, False),

        # ── genuinely finished ──────────────────────────────────────────────
        Utterance("full sentence", "check whether docker is running.", 0.6, True),
        Utterance("question", "what is using the most gpu memory?", 0.6, True),
        Utterance("exclamation", "stop!", 0.4, True),
        Utterance("command, no punctuation", "open youtube", 0.8, True),
        Utterance("short answer", "yes", 0.6, True),
        Utterance("single word command", "louder", 0.6, True),
        Utterance("noun ending", "restart the backend container", 0.9, True),
        Utterance("finished with name", "thanks friday", 0.7, True),
        Utterance("longer complete", "tell me what the tests said this morning",
                  0.8, True),
        Utterance("complete with clause", "check redis first and then the backend",
                  0.9, True),

        # ── the ceiling: trailing off and never finishing ───────────────────
        Utterance("abandoned mid-sentence", "i was going to ask about the", 3.5,
                  True, "incomplete forever — must commit anyway rather than "
                        "wait for grammar that is never coming"),
        Utterance("abandoned on a filler", "so um", 4.0, True,
                  "same: a ceiling beats waiting indefinitely"),

        # ── still speaking ──────────────────────────────────────────────────
        Utterance("mid-word, no pause", "check the back", 0.0, False,
                  "VAD still active — not an endpoint decision at all"),
        Utterance("very short pause", "check the backend", 0.15, False,
                  "a breath, not an ending"),
    ]
