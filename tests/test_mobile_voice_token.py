"""Security contracts for mobile LiveKit room-token issuance."""
from __future__ import annotations

import pytest as _pytest

# the phone voice part is optional: uv sync --extra realtime
_pytest.importorskip("livekit")

import asyncio
import base64
import uuid

import jwt
import pytest
from fastapi import HTTPException
from unittest.mock import patch

from apps.api.main import VoiceTokenRequest, get_voice_token
from friday_core.config import settings
from friday_core.security import TokenData


class _Result:
    def __init__(self, value):
        self.value = value

    def scalar_one_or_none(self):
        return self.value


class _ActiveDeviceSession:
    async def execute(self, _statement):
        return _Result(object())

    async def commit(self):
        pass


def test_voice_token_is_short_lived_room_bound_and_microphone_only():
    device_id = uuid.uuid4()
    conversation_id = uuid.uuid4()
    voice_session_id = uuid.uuid4()

    with patch.object(settings.livekit, "api_secret", "s" * 48), patch.object(
        settings.livekit,
        "url",
        "wss://livekit.example.test",
    ):
        response = asyncio.run(get_voice_token(
            VoiceTokenRequest(
                conversation_id=conversation_id,
                voice_session_id=voice_session_id,
            ),
            TokenData(device_id=str(device_id), scopes=["chat", "voice"]),
            _ActiveDeviceSession(),
        ))

    claims = jwt.decode(response.token, options={"verify_signature": False})
    video = claims["video"]
    assert response.room_name == f"baymax-{voice_session_id.hex}"
    assert response.conversation_id == conversation_id
    assert response.voice_session_id == voice_session_id
    assert response.url == "wss://livekit.example.test"
    assert claims["sub"] == str(device_id)
    assert claims["metadata"]
    assert video["room"] == response.room_name
    assert video["roomJoin"] is True
    assert video["canPublish"] is True
    assert video["canSubscribe"] is True
    assert video["canPublishData"] is False
    assert video["canPublishSources"] == ["microphone"]
    assert claims["exp"] - claims["nbf"] <= 600

    # E2EE (P0 #10): a fresh 32-byte key accompanies every token.
    assert len(base64.b64decode(response.shared_key)) == 32


def test_voice_token_issues_a_distinct_e2ee_key_per_call():
    with patch.object(settings.livekit, "api_secret", "s" * 48), patch.object(
        settings.livekit, "url", "wss://livekit.example.test",
    ):
        make = lambda: asyncio.run(get_voice_token(
            VoiceTokenRequest(conversation_id=uuid.uuid4(), voice_session_id=uuid.uuid4()),
            TokenData(device_id=str(uuid.uuid4()), scopes=["chat", "voice"]),
            _ActiveDeviceSession(),
        ))
        first, second = make(), make()

    assert first.shared_key != second.shared_key


def test_voice_token_persists_the_key_for_the_livekit_worker_to_fetch():
    """The worker isn't in this request — it looks the key up later by room
    name (see apps/agent/main.py) — so the row must actually be durable,
    not just returned in this one response."""
    import sys
    from pathlib import Path

    ROOT_DIR = Path(__file__).resolve().parent.parent
    sys.path.append(str(ROOT_DIR))
    from friday_core.database import Device, LiveKitRoomKey, async_session_maker, run_db_sync
    from sqlalchemy import delete, select

    device_id = uuid.uuid4()
    conversation_id = uuid.uuid4()
    voice_session_id = uuid.uuid4()
    room_name = f"baymax-{voice_session_id.hex}"

    async def setup():
        async with async_session_maker() as s:
            s.add(Device(
                id=device_id, name="test", device_key="x", scopes=["chat", "voice"], is_active=True,
            ))
            await s.commit()

    async def cleanup():
        async with async_session_maker() as s:
            await s.execute(delete(LiveKitRoomKey).where(LiveKitRoomKey.room_name == room_name))
            await s.execute(delete(Device).where(Device.id == device_id))
            await s.commit()
    run_db_sync(cleanup())
    run_db_sync(setup())

    with patch.object(settings.livekit, "api_secret", "s" * 48), patch.object(
        settings.livekit, "url", "wss://livekit.example.test",
    ):
        async def go():
            async with async_session_maker() as db:
                return await get_voice_token(
                    VoiceTokenRequest(conversation_id=conversation_id, voice_session_id=voice_session_id),
                    TokenData(device_id=str(device_id), scopes=["chat", "voice"]),
                    db,
                )
        response = run_db_sync(go())

    async def fetch():
        async with async_session_maker() as s:
            r = await s.execute(select(LiveKitRoomKey).where(LiveKitRoomKey.room_name == room_name))
            return r.scalar_one_or_none()
    row = run_db_sync(fetch())

    assert row is not None
    assert row.key_b64 == response.shared_key
    run_db_sync(cleanup())


def test_voice_token_requires_voice_scope():
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(get_voice_token(
            VoiceTokenRequest(
                conversation_id=uuid.uuid4(),
                voice_session_id=uuid.uuid4(),
            ),
            TokenData(device_id=str(uuid.uuid4()), scopes=["chat"]),
            _ActiveDeviceSession(),
        ))

    assert exc_info.value.status_code == 403


def test_voice_token_refuses_weak_livekit_secret():
    with patch.object(settings.livekit, "api_secret", "secret"):
        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(get_voice_token(
                VoiceTokenRequest(
                    conversation_id=uuid.uuid4(),
                    voice_session_id=uuid.uuid4(),
                ),
                TokenData(device_id=str(uuid.uuid4()), scopes=["chat", "voice"]),
                _ActiveDeviceSession(),
            ))

    assert exc_info.value.status_code == 503


def test_voice_token_refuses_cleartext_livekit_endpoint():
    with patch.object(settings.livekit, "api_secret", "s" * 48), patch.object(
        settings.livekit,
        "url",
        "ws://livekit.internal:7880",
    ):
        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(get_voice_token(
                VoiceTokenRequest(
                    conversation_id=uuid.uuid4(),
                    voice_session_id=uuid.uuid4(),
                ),
                TokenData(device_id=str(uuid.uuid4()), scopes=["chat", "voice"]),
                _ActiveDeviceSession(),
            ))

    assert exc_info.value.status_code == 503
