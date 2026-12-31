"""FRIDAY Realtime Conversation Runtime.

Phase 1 of plan.exucation.md, from `first.talk.md`.

The change this package exists to make:

    listen -> stop -> STT -> think -> wait -> speak -> restart listening

becomes

    LISTEN      continuously
    UNDERSTAND  continuously      all at once, and
    THINK       concurrently      interruptible at any moment
    SPEAK       concurrently

The current desktop loop is the first shape. It cannot produce a natural
conversation no matter how fast each stage becomes, because the stages are
serial by construction: she cannot hear you while she is speaking, and she
cannot start thinking until you have provably stopped.

The framing that matters (`first.talk.md`, closing section): FRIDAY is a
persistent realtime participant, and GPT-OSS is one component inside it —
not a text box the audio stack wraps.
"""
from __future__ import annotations

from friday_core.realtime.session import (
    BrainState,
    ConversationSession,
    InputState,
    InvalidTransition,
    OutputState,
    ToolState,
    Track,
)

__all__ = [
    "BrainState",
    "ConversationSession",
    "InputState",
    "InvalidTransition",
    "OutputState",
    "ToolState",
    "Track",
]
