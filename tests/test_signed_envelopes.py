"""mobile/IMPLEMENTATION_TRACKER.md P0 #9: signed sequence-numbered event
envelopes.

A device using the asymmetric identity (has a public_key on file) must
sign its "chat" envelopes with the same Keystore private key it uses for
device auth — proof the message came from the phone itself, not just
whoever holds a possibly-stolen bearer access token. Legacy shared-
device_key devices have no Keystore keypair and are unaffected.

Same MockWebSocket-direct-call pattern as tests/test_client_migration.py
and tests/test_turn_idempotency.py.
"""
from __future__ import annotations

import asyncio
import base64
import json
import sys
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "apps/api"))
sys.path.append(str(ROOT_DIR / "apps/agent"))
sys.path.append(str(ROOT_DIR))

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from sqlalchemy import delete

from apps.api.main import websocket_endpoint  # noqa: E402
from friday_core.database import Device, ProcessedTurn, async_session_maker, run_db_sync  # noqa: E402
from friday_core.security import create_access_token  # noqa: E402


class MockWebSocket:
    def __init__(self, token, host="127.0.0.1", receive_queue=None):
        self.client = MagicMock()
        self.client.host = host
        self.query_params = {}
        self.headers = {"sec-websocket-protocol": f"friday-auth-{token}"}
        self.sent_messages = []
        self._recv_idx = 0
        self._receive_queue = receive_queue or []

    async def accept(self):
        pass

    async def receive_json(self):
        if self._recv_idx >= len(self._receive_queue):
            await asyncio.sleep(1.5)
            raise asyncio.CancelledError("end_of_test")
        msg = self._receive_queue[self._recv_idx]
        self._recv_idx += 1
        return msg

    async def send_json(self, data):
        self.sent_messages.append(data)

    async def send_text(self, data):
        self.sent_messages.append(json.loads(data))

    async def close(self, code=1000, reason=""):
        pass


@pytest.fixture(autouse=True)
def clean_db():
    async def _clean():
        async with async_session_maker() as s:
            await s.execute(delete(ProcessedTurn))
            await s.execute(delete(Device))
            await s.commit()
    run_db_sync(_clean())
    yield
    run_db_sync(_clean())


def run(coro):
    return run_db_sync(coro)


def _gen_keypair():
    private_key = ec.generate_private_key(ec.SECP256R1())
    public_pem = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode("utf-8")
    return private_key, public_pem


async def _seed_device(public_key: str | None) -> uuid.UUID:
    device_id = uuid.uuid4()
    async with async_session_maker() as s:
        s.add(Device(
            id=device_id, name="pixel", device_key=None, public_key=public_key,
            scopes=["chat", "voice"], is_active=True,
        ))
        await s.commit()
    return device_id


def _sign_envelope(private_key, msg_type, turn_id, sequence, text) -> str:
    payload = f"{msg_type}:{sequence}:{turn_id or ''}:{text or ''}"
    signature = private_key.sign(payload.encode("utf-8"), ec.ECDSA(hashes.SHA256()))
    return base64.b64encode(signature).decode("ascii")


def _mock_orchestrator():
    mock_orchestrator = MagicMock()
    mock_output = MagicMock()
    mock_output.display_text = "ok"
    mock_output.speech_text = "ok"
    mock_output.generation_id = "gen"
    mock_output.thinking = None
    mock_orchestrator.process_turn.return_value = mock_output
    return mock_orchestrator


def test_asymmetric_device_chat_without_a_signature_is_rejected():
    priv, pub = _gen_keypair()
    device_id = run(_seed_device(pub))
    token = create_access_token(str(device_id), ["chat", "voice"])

    async def go():
        msgs = [{"type": "chat", "text": "hi", "turn_id": "t1", "sequence": 1}]
        ws = MockWebSocket(token=token, receive_queue=msgs)
        mock_orch = _mock_orchestrator()
        with patch("apps.api.main.orchestrator", mock_orch):
            try:
                await websocket_endpoint(ws)
            except asyncio.CancelledError:
                pass
        assert mock_orch.process_turn.call_count == 0
        failures = [m for m in ws.sent_messages if m.get("type") == "turn.failed"]
        assert len(failures) == 1
        assert "signature" in failures[0]["reason"]

    run(go())


def test_asymmetric_device_chat_with_a_valid_signature_processes_normally():
    priv, pub = _gen_keypair()
    device_id = run(_seed_device(pub))
    token = create_access_token(str(device_id), ["chat", "voice"])

    async def go():
        sig = _sign_envelope(priv, "chat", "t2", 1, "hello")
        msgs = [{"type": "chat", "text": "hello", "turn_id": "t2", "sequence": 1, "sig": sig}]
        ws = MockWebSocket(token=token, receive_queue=msgs)
        mock_orch = _mock_orchestrator()
        with patch("apps.api.main.orchestrator", mock_orch):
            try:
                await websocket_endpoint(ws)
            except asyncio.CancelledError:
                pass
        assert mock_orch.process_turn.call_count == 1
        failures = [m for m in ws.sent_messages if m.get("type") == "turn.failed"]
        assert len(failures) == 0

    run(go())


def test_asymmetric_device_chat_with_a_tampered_signature_is_rejected():
    priv, pub = _gen_keypair()
    device_id = run(_seed_device(pub))
    token = create_access_token(str(device_id), ["chat", "voice"])

    async def go():
        # Signed over different text than what's actually sent.
        sig = _sign_envelope(priv, "chat", "t3", 1, "the original message")
        msgs = [{"type": "chat", "text": "a different message", "turn_id": "t3", "sequence": 1, "sig": sig}]
        ws = MockWebSocket(token=token, receive_queue=msgs)
        mock_orch = _mock_orchestrator()
        with patch("apps.api.main.orchestrator", mock_orch):
            try:
                await websocket_endpoint(ws)
            except asyncio.CancelledError:
                pass
        assert mock_orch.process_turn.call_count == 0
        failures = [m for m in ws.sent_messages if m.get("type") == "turn.failed"]
        assert len(failures) == 1

    run(go())


def test_signature_from_the_wrong_device_is_rejected():
    _, pub_a = _gen_keypair()
    device_a = run(_seed_device(pub_a))
    priv_b, _ = _gen_keypair()
    token = create_access_token(str(device_a), ["chat", "voice"])

    async def go():
        sig = _sign_envelope(priv_b, "chat", "t4", 1, "hi")
        msgs = [{"type": "chat", "text": "hi", "turn_id": "t4", "sequence": 1, "sig": sig}]
        ws = MockWebSocket(token=token, receive_queue=msgs)
        mock_orch = _mock_orchestrator()
        with patch("apps.api.main.orchestrator", mock_orch):
            try:
                await websocket_endpoint(ws)
            except asyncio.CancelledError:
                pass
        assert mock_orch.process_turn.call_count == 0

    run(go())


def test_legacy_device_without_a_public_key_is_unaffected():
    device_id = run(_seed_device(public_key=None))
    token = create_access_token(str(device_id), ["chat", "voice"])

    async def go():
        msgs = [{"type": "chat", "text": "hi from a legacy device", "turn_id": "t5", "sequence": 1}]
        ws = MockWebSocket(token=token, receive_queue=msgs)
        mock_orch = _mock_orchestrator()
        with patch("apps.api.main.orchestrator", mock_orch):
            try:
                await websocket_endpoint(ws)
            except asyncio.CancelledError:
                pass
        assert mock_orch.process_turn.call_count == 1
        failures = [m for m in ws.sent_messages if m.get("type") == "turn.failed"]
        assert len(failures) == 0

    run(go())
