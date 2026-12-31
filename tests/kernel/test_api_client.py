"""tests/kernel/test_api_client.py

Unit tests for client proxy routing in ConversationOrchestrator.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR / "backend"))
sys.path.insert(0, str(ROOT_DIR))

import pytest
from friday_core.orchestrator import ConversationOrchestrator
from friday_core.turn import TurnOutput


def test_orchestrator_delegation_to_central_runtime():
    # Load actual config to avoid MagicMock type errors during persona initialization
    from friday import config
    cfg_path = Path(__file__).resolve().parent.parent.parent / "backend" / "config.yaml"
    cfg = config.load(str(cfg_path))
    cfg.llm.stream_speech = False
    
    orchestrator = ConversationOrchestrator(cfg=cfg)

    # 1. Without FRIDAY_RUNTIME_CLIENT=true: should run local execution path
    # We patch respond methods to verify local path is invoked
    with patch.object(orchestrator.brain, "respond") as mock_respond, \
         patch.dict(os.environ, {"FRIDAY_RUNTIME_CLIENT": "false"}):
        
        mock_respond.return_value = TurnOutput(display_text="local_reply")
        res = orchestrator.process_turn("hello", source="pc", speak=False)
        assert res.display_text == "local_reply"
        assert mock_respond.called

    # 2. With FRIDAY_RUNTIME_CLIENT=true: should delegate to central API via requests
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "display_text": "remote_reply",
        "speech_text": "remote_speech",
        "generation_id": "gen_123",
        "thinking": "remote_thinking",
        "tool_events": [
            {"name": "get_time", "args": {}, "result": "12:00", "risk_level": "R0"}
        ]
    }

    with patch("requests.post", return_value=mock_response) as mock_post, \
         patch.dict(os.environ, {"FRIDAY_RUNTIME_CLIENT": "true", "FRIDAY_RUNTIME_URL": "http://test-server"}):
         
        res = orchestrator.process_turn("hello", source="pc", speak=False)
        
        assert res.display_text == "remote_reply"
        assert res.speech_text == "remote_speech"
        assert res.generation_id == "gen_123"
        assert len(res.tool_events) == 1
        assert res.tool_events[0].name == "get_time"
        
        mock_post.assert_called_once_with(
            "http://test-server/api/v1/process_turn",
            json={"text": "hello", "source": "pc", "speak": False,
                  "extra_system": None, "num_predict": None, "conversation_id": None},
            timeout=120
        )


def test_streaming_turn_delegates_to_authoritative_runtime():
    orchestrator = object.__new__(ConversationOrchestrator)
    response = MagicMock()
    response.__enter__.return_value = response
    response.__exit__.return_value = False
    response.iter_lines.return_value = [
        '{"type":"sentence","text":"first sentence"}',
        '{"type":"sentence","text":"second sentence"}',
        '{"type":"final","turn":{"display_text":"done","speech_text":"done",'
        '"generation_id":"gen","thinking":"","tool_events":[]}}',
    ]
    received = []

    with patch("requests.post", return_value=response) as mock_post, patch.dict(
        os.environ,
        {
            "FRIDAY_RUNTIME_CLIENT": "true",
            "FRIDAY_RUNTIME_STRICT": "true",
            "FRIDAY_RUNTIME_URL": "http://runtime",
        },
    ):
        result = orchestrator.process_turn(
            "hello",
            source="phone_voice",
            speak=True,
            on_sentence=received.append,
        )

    assert received == ["first sentence", "second sentence"]
    assert result.display_text == "done"
    mock_post.assert_called_once_with(
        "http://runtime/api/v1/process_turn/stream",
        json={
            "text": "hello",
            "source": "phone_voice",
            "speak": True,
            "extra_system": None,
            "num_predict": None,
            "conversation_id": None,
        },
        timeout=120,
        stream=True,
    )


def test_strict_runtime_client_never_falls_back_to_a_second_brain():
    orchestrator = object.__new__(ConversationOrchestrator)

    with patch("requests.post", side_effect=OSError("offline")), patch.dict(
        os.environ,
        {"FRIDAY_RUNTIME_CLIENT": "true", "FRIDAY_RUNTIME_STRICT": "true"},
    ):
        with pytest.raises(RuntimeError, match="authoritative Runtime is unavailable"):
            orchestrator.process_turn("hello", speak=False)
