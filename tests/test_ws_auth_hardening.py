"""Security contract for the /ws endpoint and log redaction.

Pins three rules that were previously violated:

1. Credentials are never accepted from the query string — the URL lands in
   uvicorn's access log, which this process tees into observer/*.log.
2. The local control token is loopback-only and must not be a shipped default.
   It previously granted full ["chat", "voice"] scopes to anyone who guessed
   "friday".
3. Anything that looks like a credential is redacted before it reaches a log.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))
sys.path.append(str(ROOT_DIR / "apps/api"))

from apps.api.main import (  # noqa: E402
    _authenticate_ws_token,
    _redact_secrets,
)
from friday_core.security import WEAK_SECRETS  # noqa: E402

STRONG_TOKEN = "test-local-control-token-9f3a1c"


# ── Local control token ────────────────────────────────────────────────────

def test_shipped_default_tokens_are_rejected(monkeypatch):
    """'friday' was the committed default. It must authenticate nothing."""
    from apps.api.main import settings

    for weak in ("friday", "ak", "baymax", "changeme", "secret"):
        monkeypatch.setattr(settings.phone, "token", weak)
        assert _authenticate_ws_token(weak, "127.0.0.1") is None, (
            f"weak token {weak!r} was accepted"
        )


def test_weak_token_list_covers_the_names_this_project_shipped():
    """apps/api/main.py, backend/friday/phone.py and Doctor all read this ONE
    list (friday_core.security.WEAK_SECRETS) — no more per-file copies."""
    for shipped in ("friday", "ak", "baymax"):
        assert shipped in WEAK_SECRETS


def test_local_token_works_over_loopback(monkeypatch):
    from apps.api.main import settings

    monkeypatch.setattr(settings.phone, "token", STRONG_TOKEN)
    token_data = _authenticate_ws_token(STRONG_TOKEN, "127.0.0.1")
    assert token_data is not None
    # The local HUD is not a paired device and gets no voice scope.
    assert token_data.scopes == ["chat"]


@pytest.mark.parametrize("remote_host", ["100.64.1.5", "192.168.1.22", "10.0.0.7"])
def test_local_token_is_refused_from_non_loopback(monkeypatch, remote_host):
    """Even inside Tailscale, a network peer must present a real device JWT."""
    from apps.api.main import settings

    monkeypatch.setattr(settings.phone, "token", STRONG_TOKEN)
    assert _authenticate_ws_token(STRONG_TOKEN, remote_host) is None


def test_garbage_token_is_refused(monkeypatch):
    from apps.api.main import settings

    monkeypatch.setattr(settings.phone, "token", STRONG_TOKEN)
    assert _authenticate_ws_token("not-a-real-jwt", "127.0.0.1") is None


def test_real_device_jwt_is_accepted_from_the_network(monkeypatch):
    from apps.api.main import settings
    from friday_core.security import create_access_token

    monkeypatch.setattr(settings.phone, "token", STRONG_TOKEN)
    jwt_token = create_access_token("11111111-2222-3333-4444-555555555555", ["chat", "voice"])

    token_data = _authenticate_ws_token(jwt_token, "100.64.1.5")
    assert token_data is not None
    assert token_data.device_id == "11111111-2222-3333-4444-555555555555"
    assert "voice" in token_data.scopes


# ── Query-string rejection ─────────────────────────────────────────────────

def test_endpoint_source_never_reads_a_token_from_query_params():
    """Guard the source itself: reading query_params['token'] is the bug."""
    src = (ROOT_DIR / "apps" / "api" / "main.py").read_text(encoding="utf-8")
    ws_section = src.split('@app.websocket("/ws")', 1)[1]
    assert 'query_params["token"]' not in ws_section
    assert "token = query_params" not in ws_section


# ── Log redaction ──────────────────────────────────────────────────────────

@pytest.mark.parametrize(
    "raw",
    [
        'GET /ws?token=SX1bLPHf15l-_FvCOIcZZn4IaA5 HTTP/1.1" 200',
        'access_token=abc123def456 was used',
        '{"token": "SX1bLPHf15l-_FvCOIcZ"}',
        '{"refresh_token": "zzz-secret-value"}',
        "password=hunter2",
    ],
)
def test_credentials_are_redacted_from_log_lines(raw):
    out = _redact_secrets(raw)
    assert "<REDACTED>" in out
    for leaked in ("SX1bLPHf15l-_FvCOIcZ", "abc123def456", "hunter2", "zzz-secret-value"):
        assert leaked not in out


def test_jwts_are_redacted_from_log_lines():
    jwt_like = ("eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"
                ".eyJzdWIiOiIxMjM0NSJ9"
                ".dBjftJeZ4CVPmB92K27uhbUJU1p1r_wW1gFWFOEjXk")
    out = _redact_secrets(f"authorization bearer {jwt_like} accepted")
    assert jwt_like not in out
    assert "<REDACTED>" in out


def test_redaction_leaves_ordinary_lines_alone():
    line = "orchestrator processed turn in 412ms with 3 tool events"
    assert _redact_secrets(line) == line
