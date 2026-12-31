"""Contracts for the first secure BAYMAX mobile control-plane milestone."""
from __future__ import annotations

import asyncio
import uuid
from pathlib import Path

from sqlalchemy.dialects import postgresql

from friday_core.event_bus import EventBus


ROOT = Path(__file__).resolve().parent.parent
MOBILE = ROOT / "mobile" / "app" / "src" / "main"
KOTLIN = MOBILE / "java" / "com" / "friday" / "companion"


def test_release_manifest_disables_cleartext_and_backup():
    manifest = (MOBILE / "AndroidManifest.xml").read_text(encoding="utf-8")

    assert 'android:usesCleartextTraffic="false"' in manifest
    assert 'android:networkSecurityConfig="@xml/network_security_config"' in manifest
    assert 'android:allowBackup="false"' in manifest
    assert 'android:dataExtractionRules="@xml/data_extraction_rules"' in manifest


def test_credentials_are_keystore_encrypted_and_not_exposed_in_settings_ui():
    secure_store = (KOTLIN / "SecureCredentialStore.kt").read_text(encoding="utf-8")
    prefs = (KOTLIN / "Prefs.kt").read_text(encoding="utf-8")
    layout = (MOBILE / "res" / "layout" / "activity_main.xml").read_text(encoding="utf-8")

    assert "KeyStore.getInstance(KEYSTORE)" in secure_store
    assert 'KEYSTORE = "AndroidKeyStore"' in secure_store
    assert "AES/GCM/NoPadding" in secure_store
    for credential in ("token", "refresh_token", "device_key"):
        assert f'credentials.put("{credential}"' in prefs
    assert 'android:id="@+id/token"' not in layout


def test_mobile_uses_one_secure_gateway_and_durable_replay_envelope():
    gateway = (KOTLIN / "GatewayEndpoint.kt").read_text(encoding="utf-8")
    service = (KOTLIN / "FridayService.kt").read_text(encoding="utf-8")
    sessions = (KOTLIN / "SessionStore.kt").read_text(encoding="utf-8")

    assert '"https://$authority/' in gateway
    assert '"wss://$authority/ws"' in gateway
    assert 'p.gateway().websocket()' in service
    assert 'envelope("catch_up")' in service
    assert 'envelope("event_ack")' in service
    for field in ("conversation_id", "voice_session_id", "turn_id", "sequence"):
        assert f'"{field}"' in service or f'"{field}"' in sessions
    assert "last_seen_event_id" in sessions


def test_voice_send_failure_and_text_fallback_are_terminal_states():
    service = (KOTLIN / "FridayService.kt").read_text(encoding="utf-8")
    voice = (KOTLIN / "VoiceManager.kt").read_text(encoding="utf-8")

    assert "if (!accepted)" in service
    assert "armReplyTimeout(turnId)" in service
    assert "onReplyDeliveredWithoutAudio" in service
    assert "onTurnDeliveryFailed" in service
    assert "fun onReplyDeliveredWithoutAudio" in voice
    assert "fun onTurnDeliveryFailed" in voice


class _Scalars:
    def all(self):
        return []


class _Result:
    def scalars(self):
        return _Scalars()


class _CapturingSession:
    def __init__(self):
        self.statement = None

    async def execute(self, statement):
        self.statement = statement
        return _Result()


def test_event_replay_query_is_scoped_to_authenticated_device_and_conversation():
    session = _CapturingSession()
    device_id = uuid.uuid4()
    conversation_id = uuid.uuid4()

    asyncio.run(EventBus().get_events_since(
        41,
        session,
        device_id=device_id,
        conversation_id=conversation_id,
    ))

    compiled = str(session.statement.compile(
        dialect=postgresql.dialect(),
        compile_kwargs={"literal_binds": True},
    ))
    assert "events.id > 41" in compiled
    assert f"events.device_id = '{device_id}'" in compiled
    assert f"events.conversation_id = '{conversation_id}'" in compiled
    assert "events.device_id IS NULL AND events.conversation_id IS NULL" in compiled


def test_tracker_records_mobile_release_gates():
    tracker = (ROOT / "mobile" / "IMPLEMENTATION_TRACKER.md").read_text(encoding="utf-8")

    assert "## Release gates" in tracker
    assert "## M0 — control-plane and security foundation" in tracker
    assert "## M1 — continuous central voice" in tracker
    assert "## M3 — mobile presence and context" in tracker
