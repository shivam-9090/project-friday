"""The LiveKit media worker can stream through the authoritative API Runtime."""
from __future__ import annotations

import asyncio
import json
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from apps.api.main import (
    ProcessTurnRequest,
    api_process_turn_stream,
    require_internal_runtime,
)
from fastapi import HTTPException
from friday_core.turn import TurnOutput


def test_runtime_stream_emits_sentences_then_one_final_turn():
    conversation_id = uuid.uuid4()
    runtime = MagicMock()

    def process(text, **kwargs):
        kwargs["on_sentence"]("one")
        kwargs["on_sentence"]("two")
        return TurnOutput(
            display_text="complete",
            speech_text="complete",
            generation_id="generation-1",
        )

    runtime.process_turn.side_effect = process

    async def collect():
        with patch("apps.api.main.orchestrator", runtime):
            response = await api_process_turn_stream(ProcessTurnRequest(
                text="hello",
                source="phone_voice",
                speak=True,
                conversation_id=conversation_id,
            ))
            return [json.loads(chunk) async for chunk in response.body_iterator]

    events = asyncio.run(collect())

    assert [event["type"] for event in events] == ["sentence", "sentence", "final"]
    assert [event["text"] for event in events[:2]] == ["one", "two"]
    assert events[-1]["turn"]["display_text"] == "complete"
    call = runtime.process_turn.call_args
    assert call.kwargs["conversation_id"] == conversation_id
    assert call.kwargs["source"] == "phone_voice"


def test_internal_runtime_allows_loopback_and_rejects_untrusted_tailnet_client():
    loopback = SimpleNamespace(
        client=SimpleNamespace(host="127.0.0.1"),
        headers={},
    )
    asyncio.run(require_internal_runtime(loopback))

    remote = SimpleNamespace(
        client=SimpleNamespace(host="100.64.0.10"),
        headers={},
    )
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(require_internal_runtime(remote))
    assert exc_info.value.status_code == 403


def test_internal_runtime_accepts_strong_service_token():
    token = "runtime-service-token-" + "x" * 32
    request = SimpleNamespace(
        client=SimpleNamespace(host="100.64.0.10"),
        headers={"authorization": f"Bearer {token}"},
    )
    with patch.dict("os.environ", {"FRIDAY_RUNTIME_SERVICE_TOKEN": token}):
        asyncio.run(require_internal_runtime(request))
