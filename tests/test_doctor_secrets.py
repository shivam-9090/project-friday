"""Doctor's secrets check — a preflight FAILURE (not a runtime warning that
scrolls by) for exactly the class of bug that shipped once already: a blank
committed config.yaml phone.token silently disabled the phone hub's auth
check entirely, because friday.config.load() never merges in PHONE_HUB_TOKEN
on its own.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))
sys.path.append(str(ROOT_DIR))


def test_is_weak_secret_covers_shipped_defaults_and_blanks():
    from friday_core.security import is_weak_secret

    for weak in ("friday", "ak", "baymax", "", None, "changeme",
                 "friday_development_jwt_secret_key_change_me", "friday_secure_pass"):
        assert is_weak_secret(weak), f"{weak!r} should be flagged weak"


def test_is_weak_secret_accepts_a_real_rotated_value():
    from friday_core.security import is_weak_secret

    assert not is_weak_secret("k3x9-a-genuinely-random-64-char-value-abcdef1234567890")


def test_doctor_passes_with_strong_secrets(monkeypatch):
    from friday_core.config import settings
    from friday.doctor import Doctor

    monkeypatch.setattr(settings.security, "jwt_secret", "a-real-64-char-random-jwt-secret-value-xyz")
    monkeypatch.setattr(settings.phone, "token", "a-real-random-phone-token-abc123")
    monkeypatch.setattr(settings.db, "password", "a-real-random-db-password-def456")

    doc = Doctor()
    doc._check_secrets()
    assert doc.issues == []


@pytest.mark.parametrize("field,path", [
    ("jwt_secret", "security"),
    ("token", "phone"),
    ("password", "db"),
])
def test_doctor_fails_when_any_one_secret_is_weak(monkeypatch, field, path):
    """This is the exact shape of the regression: one weak value among
    otherwise-strong ones must still be caught, not averaged away."""
    from friday_core.config import settings
    from friday.doctor import Doctor

    monkeypatch.setattr(settings.security, "jwt_secret", "a-real-64-char-random-jwt-secret-value-xyz")
    monkeypatch.setattr(settings.phone, "token", "a-real-random-phone-token-abc123")
    monkeypatch.setattr(settings.db, "password", "a-real-random-db-password-def456")

    monkeypatch.setattr(getattr(settings, path), field, "friday")

    doc = Doctor()
    doc._check_secrets()
    assert len(doc.issues) == 1, doc.issues


def test_doctor_flags_a_real_secret_committed_in_config_yaml(monkeypatch, tmp_path):
    """config.yaml is tracked by git — a real token there is a leaked secret,
    not just a misconfiguration. Doctor must call this out even though it's
    a *lower*-severity finding than a missing/weak one (warned, not failed
    the same way — see the source), since a value existing there at all is
    the actual mistake to fix, regardless of how strong the value looks."""
    from friday_core.config import settings
    from friday.doctor import Doctor
    import friday.config as friday_config

    monkeypatch.setattr(settings.security, "jwt_secret", "a-real-64-char-random-jwt-secret-value-xyz")
    monkeypatch.setattr(settings.phone, "token", "a-real-random-phone-token-abc123")
    monkeypatch.setattr(settings.db, "password", "a-real-random-db-password-def456")

    from types import SimpleNamespace
    fake_cfg = SimpleNamespace(phone=SimpleNamespace(token="a-real-secret-someone-committed"))
    monkeypatch.setattr(friday_config, "load", lambda *a, **kw: fake_cfg)

    doc = Doctor()
    doc._check_secrets()
    assert any("config.yaml" in issue for issue in doc.issues), doc.issues


def test_doctor_check_all_includes_secrets_check():
    """Guard the wiring — the check existing but never being called was
    exactly how the last regression stayed invisible."""
    import inspect
    from friday.doctor import Doctor

    src = inspect.getsource(Doctor.check_all)
    assert "_check_secrets" in src


# ── One shared list, not three independent copies ──────────────────────────

def test_phone_hub_and_api_and_security_share_one_weak_secret_source():
    for path in ("backend/friday/phone.py", "apps/api/main.py"):
        src = (ROOT_DIR / path).read_text(encoding="utf-8")
        assert "is_weak_secret" in src, f"{path} should delegate to friday_core.security"
        # No re-declared local frozenset/tuple of weak tokens.
        assert "_WEAK_TOKENS = " not in src
        assert "_WEAK_LOCAL_TOKENS = " not in src
