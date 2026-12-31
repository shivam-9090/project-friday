"""The audio session changes. The conversation does not.

P1.5.1 of plan.exucation.md, implementing `first.talk.md` §16.

    Desktop:  conversation = conv_42
    You leave the desk.
    Phone connects: conversation = conv_42
    You say: "Continue."
    FRIDAY already knows what was happening.

    Acceptance: begin on desktop, walk away, continue on phone with
    "continue" — zero context loss.

The distinction §16 is drawing is between two things this codebase has always
conflated: the *voice session* (a microphone, a speaker, a WebRTC connection —
a property of a device) and the *conversation* (what is being talked about —
not a property of any device at all). Picking up your phone changes the first
and should not touch the second.

Getting it wrong in the obvious way produces three slightly different people:
desktop FRIDAY, phone FRIDAY and LiveKit FRIDAY, each with their own idea of
what you just said. §15 names that failure directly.

**Zero context loss means the transcript travels, not just the id.** A shared
`conversation_id` that resolves to an empty session is a handoff in name only —
"continue" would be answered with "continue what?", which is the exact failure
the acceptance criterion exists to catch. So the recent exchange rides on the
session itself, bounded, and is what a joining device reads.

**A handoff retires the previous voice session.** Two devices both believing
they are live means two microphones, two speakers, and her own voice arriving
from a room she is not in. The old session is recorded as previous rather than
forgotten, so a device that comes back can tell it was superseded instead of
silently talking to nobody.
"""
from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass

from friday_core.realtime.session import ConversationSession

#: What "pick up where we left off" sounds like. Deliberately a closed set of
#: whole utterances: a substring match would fire on "continue the deployment",
#: which is a command, not a request to resume.
_CONTINUATIONS = frozenset({
    "continue", "carry on", "keep going", "go on", "resume", "carry on then",
    "where were we", "where was i", "where did we leave off",
    "what were we talking about", "what were we saying", "as i was saying",
    "back to it", "back to that", "continue please", "ok continue",
    "so continue", "you were saying", "carry on with that",
})

_WORD = re.compile(r"[a-z']+")


def is_continuation(text: str) -> bool:
    """Whether this utterance is asking to resume rather than asking for
    something new."""
    words = " ".join(_WORD.findall((text or "").lower()))
    return bool(words) and words in _CONTINUATIONS


@dataclass
class Handoff:
    """What happened when a device took over a conversation."""

    conversation_id: str
    voice_session_id: str
    previous_voice_session: str | None
    from_device: str | None
    to_device: str | None
    turns_carried: int
    tools_still_running: int

    @property
    def took_over(self) -> bool:
        """Whether this actually superseded another device."""
        return bool(self.previous_voice_session)

    def __str__(self) -> str:  # pragma: no cover - debugging convenience
        return (f"{self.conversation_id}: {self.from_device or '-'} -> "
                f"{self.to_device or '-'} ({self.turns_carried} turns)")


def hand_off(session: ConversationSession, *, device_id: str,
             voice_session_id: str | None = None) -> Handoff:
    """Attach `device_id` to an existing conversation.

    The conversation id does not change — that is the entire point. What
    changes is which device is holding the microphone.
    """
    previous = session.voice_session_id
    from_device = session.device_id
    if previous and previous != voice_session_id:
        session.previous_sessions.append(previous)

    session.voice_session_id = voice_session_id or f"vs_{uuid.uuid4().hex[:12]}"
    session.device_id = device_id
    session.last_activity = time.time()

    return Handoff(
        conversation_id=session.conversation_id,
        voice_session_id=session.voice_session_id,
        previous_voice_session=previous,
        from_device=from_device,
        to_device=device_id,
        turns_carried=len(session.transcript),
        tools_still_running=len(session.running_tools),
    )


def is_superseded(session: ConversationSession, voice_session_id: str) -> bool:
    """Whether this voice session has been taken over by another device.

    A device that has been superseded must stop listening. Without this it
    keeps a microphone open on a conversation someone else is having, which is
    two devices answering the same person.
    """
    if not voice_session_id:
        return False
    return (voice_session_id != session.voice_session_id
            and voice_session_id in session.previous_sessions)


def resume_context(session: ConversationSession, *, turns: int = 6) -> str:
    """What was happening, in the words it happened in.

    Fed to the model as context when someone says "continue". Deliberately the
    actual exchange rather than a summary: a summary of six lines is longer
    than the six lines, and loses the thing that makes resumption work — what
    was literally last said.
    """
    lines = []
    if session.context_summary:
        lines.append(session.context_summary.strip())

    for entry in session.transcript[-turns:]:
        role = entry.get("role") or "user"
        text = (entry.get("text") or "").strip()
        if text:
            lines.append(f"{'you' if role == 'user' else 'friday'}: {text}")

    running = [str(name) for name in session.running_tools]
    if running:
        # A job still running is the most important thing to carry across a
        # handoff: the user walked away FROM it, and it is the likeliest
        # subject of "continue".
        lines.append(f"still running: {', '.join(running)}")

    return "\n".join(lines)


def resume_prompt(session: ConversationSession, *, turns: int = 6) -> str | None:
    """The system note handed to the model for a continuation turn.

    None when there is genuinely nothing to resume — better to answer
    "continue what?" honestly than to invent a thread.
    """
    context = resume_context(session, turns=turns)
    if not context.strip():
        return None
    return ("he has moved to another device and asked you to continue. this is "
            "where the conversation was — pick it up naturally, do not "
            "summarise it back to him, and do not greet him again.\n\n"
            + context)


def carried_context_is_intact(before: ConversationSession,
                              after: ConversationSession) -> bool:
    """Whether a handoff preserved everything that matters.

    Exists because "zero context loss" is the acceptance criterion, and a
    criterion nobody can evaluate is a wish. Compares what must survive — the
    conversation, the exchange, the detached work — and ignores what must
    change.
    """
    return (before.conversation_id == after.conversation_id
            and before.transcript == after.transcript
            and before.running_tools == after.running_tools
            and before.context_summary == after.context_summary)
