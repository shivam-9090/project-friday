"""friday_core/kernel/events.py

Kernel execution event type definitions.

These events are emitted by the Kernel during execution and consumed by:
- The EventBus (for phone / dashboard realtime updates)
- The mobile Android app state machine
- The TTS layer (to know when to interrupt, queue, or speak)

Event names match the table in kernel.build.md §Phase 5.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal


KernelEventType = Literal[
    "turn.accepted",
    "turn.listening",
    "turn.thinking",
    "plan.compiled",
    "approval.required",
    "tool.started",
    "tool.completed",
    "tool.failed",
    "assistant.delta",
    "turn.speaking",
    "turn.completed",
    "turn.failed",
    "turn.cancelled",
]


@dataclass
class KernelEvent:
    """One event emitted by the kernel during a conversation turn."""
    event: KernelEventType
    request_id: str
    conversation_id: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.utcnow)

    def as_dict(self) -> dict:
        return {
            "event": self.event,
            "request_id": self.request_id,
            "conversation_id": self.conversation_id,
            "payload": self.payload,
            "timestamp": self.timestamp.isoformat(),
        }
