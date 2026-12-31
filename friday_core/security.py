"""Security, cryptography, and token (JWT) helper functions for device pairing and access control."""
from __future__ import annotations

import secrets
import time
from datetime import datetime, timedelta
import hashlib
from pathlib import Path

# Values that shipped as defaults somewhere in this project's history
# (.env.example, config.yaml, mobile Prefs.kt) — if one of these is still in
# use for a real secret, it's public knowledge and must never authenticate
# anything. This is the ONE list: apps/api/main.py's WebSocket auth,
# backend/friday/phone.py's PhoneHub, and Doctor's preflight check all read
# from here, instead of each keeping (and inevitably drifting from) their own
# copy — which is exactly how the phone hub kept accepting "friday" as a
# token for a while after the API server started refusing it.
WEAK_SECRETS = frozenset({
    "friday", "ak", "baymax", "changeme", "token", "secret", "password", "",
    "friday_development_jwt_secret_key_change_me", "friday_secure_pass",
})


def is_weak_secret(value: str | None) -> bool:
    """True if `value` is empty or one of the known-public shipped defaults."""
    if not value:
        return True
    return value.strip().lower() in WEAK_SECRETS


class NightOpsPolicy:
    """Policy engine that enforces session contracts during NightOps autonomous executions."""
    def __init__(self, allowed_workspaces: list[str], allowed_caps: list[str], forbidden_caps: list[str]):
        self.allowed_workspaces = [str(Path(w).resolve()) for w in allowed_workspaces]
        self.allowed_caps = set(allowed_caps)
        self.forbidden_caps = set(forbidden_caps)

    def is_action_allowed(self, capability: str) -> bool:
        # Default safety: sudo is ALWAYS forbidden
        if capability == "sudo" or capability in self.forbidden_caps:
            return False
        # Push/merge/deploy are always forbidden
        always_blocked = {
            "github_push",
            "create_pull_request",
            "merge_branch",
            "production_deploy",
            "production_database_write",
            "cloud_billing_change"
        }
        if capability in always_blocked:
            return False
        if capability in self.forbidden_caps:
            return False
        return capability in self.allowed_caps

    def is_path_safe(self, path: str | Path) -> bool:
        try:
            resolved_target = Path(path).resolve()
        except Exception:
            return False

        for ws in self.allowed_workspaces:
            try:
                resolved_ws = Path(ws).resolve()
                if resolved_target == resolved_ws or resolved_ws in resolved_target.parents:
                    return True
            except Exception:
                continue
        return False

import jwt
from pydantic import BaseModel

from friday_core.config import settings


class TokenData(BaseModel):
    device_id: str
    scopes: list[str]


def hash_device_key(device_key: str) -> str:
    """Generate a secure SHA-256 hash of a device's secret key for storage."""
    return hashlib.sha256(device_key.encode("utf-8")).hexdigest()


def generate_challenge_nonce() -> str:
    """A random, URL-safe nonce for a device to sign — proof of possession
    of the matching Keystore-resident private key, replacing the shared
    device_key secret (mobile/IMPLEMENTATION_TRACKER.md M0)."""
    return secrets.token_urlsafe(32)


def verify_device_signature(public_key_pem: str, nonce: str, signature_b64: str) -> bool:
    """True if `signature_b64` (base64-encoded DER ECDSA signature) is a
    valid signature over `nonce` (its exact utf-8 bytes) under the EC
    public key in `public_key_pem`. Never raises — a malformed key,
    malformed signature, or genuine mismatch are all just "not valid";
    the caller shouldn't have to distinguish parse errors from bad auth."""
    try:
        import base64

        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec

        public_key = serialization.load_pem_public_key(public_key_pem.encode("utf-8"))
        if not isinstance(public_key, ec.EllipticCurvePublicKey):
            return False
        signature = base64.b64decode(signature_b64, validate=True)
        try:
            public_key.verify(signature, nonce.encode("utf-8"), ec.ECDSA(hashes.SHA256()))
        except InvalidSignature:
            return False
        return True
    except Exception:  # noqa: BLE001 — malformed input must fail closed, not 500
        return False


def approval_payload_string(approval_id: str, tool_name: str, arguments: dict | None) -> str:
    """The exact bytes a device must sign to give payload-bound biometric
    approval for an R2/R3 tool call (mobile/IMPLEMENTATION_TRACKER.md M4
    "payload-bound BiometricPrompt approval"). Computed identically on
    both sides from the same stored (approval_id, tool_name, arguments) —
    the server hands this exact string to the phone as part of the
    approval-request payload, so the phone signs it verbatim rather than
    reconstructing JSON itself, which would risk cross-platform encoding
    drift (float formatting, key ordering, unicode escaping)."""
    import json

    encoded_args = json.dumps(arguments or {}, sort_keys=True, separators=(",", ":"))
    return f"{approval_id}:{tool_name}:{encoded_args}"


def verify_approval_signature(
    public_key_pem: str,
    approval_id: str,
    tool_name: str,
    arguments: dict | None,
    signature_b64: str,
) -> bool:
    """True if `signature_b64` is a valid signature, under `public_key_pem`,
    over the exact payload this (approval_id, tool_name, arguments) tuple
    produces — proof the phone's owner biometrically approved THIS specific
    action, not just any action. Reuses [verify_device_signature]'s
    fail-closed ECDSA verification against a general text payload instead
    of a single-use nonce."""
    payload = approval_payload_string(approval_id, tool_name, arguments)
    return verify_device_signature(public_key_pem, payload, signature_b64)


def envelope_payload_string(msg_type: str, turn_id: str | None, sequence, text: str | None) -> str:
    """The exact bytes a device signs for a control-plane WS envelope that
    triggers a real action (mobile/IMPLEMENTATION_TRACKER.md P0 #9, "signed
    sequence-numbered event envelopes"). Binds the message type, its
    outbound sequence number (so a captured envelope can't be replayed out
    of order or reused for a different message) and, for chat/text
    commands, the text itself — not the full JSON blob, to sidestep
    cross-platform JSON re-encoding drift the same way approval signing
    does (see approval_payload_string)."""
    return f"{msg_type}:{sequence}:{turn_id or ''}:{text or ''}"


def verify_envelope_signature(
    public_key_pem: str,
    msg_type: str,
    turn_id: str | None,
    sequence,
    text: str | None,
    signature_b64: str,
) -> bool:
    """True if `signature_b64` is a valid signature, under `public_key_pem`,
    over this envelope's exact (type, sequence, turn_id, text) tuple —
    proof it was sent by the device holding the matching non-exportable
    Keystore private key, not just whoever holds a possibly-stolen bearer
    access token."""
    payload = envelope_payload_string(msg_type, turn_id, sequence, text)
    return verify_device_signature(public_key_pem, payload, signature_b64)


def generate_pairing_code() -> str:
    """Generate a friendly, short pairing code for the screen (e.g. FR-829381)."""
    # 6 random digits
    digits = "".join(str(secrets.randbelow(10)) for _ in range(6))
    return f"FR-{digits}"


def normalize_pairing_code(typed: str) -> str:
    """The phone has a number keyboard, so people type only the six digits."""
    digits = typed.strip().upper().removeprefix("FR-").replace(" ", "")
    return f"FR-{digits}"


def generate_secure_token() -> str:
    """Generate a highly secure random string for keys/tokens."""
    return secrets.token_hex(32)


def create_access_token(device_id: str, scopes: list[str], expires_delta: timedelta | None = None) -> str:
    """Create a short-lived access JWT for device authentication."""
    to_encode = {
        "sub": str(device_id),
        "scopes": scopes,
        "type": "access",
        "jti": secrets.token_hex(16),
    }
    if expires_delta:
        expire = datetime.utcnow() + expires_delta
    else:
        expire = datetime.utcnow() + timedelta(minutes=settings.security.access_token_expire_minutes)

    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(
        to_encode,
        settings.security.jwt_secret,
        algorithm=settings.security.jwt_algorithm
    )
    return encoded_jwt


def create_refresh_token(device_id: str, expires_delta: timedelta | None = None) -> str:
    """Create a long-lived refresh JWT used to obtain new access tokens."""
    to_encode = {
        "sub": str(device_id),
        "type": "refresh",
        "jti": secrets.token_hex(16),
    }
    if expires_delta:
        expire = datetime.utcnow() + expires_delta
    else:
        expire = datetime.utcnow() + timedelta(days=settings.security.refresh_token_expire_days)

    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(
        to_encode,
        settings.security.jwt_secret,
        algorithm=settings.security.jwt_algorithm
    )
    return encoded_jwt


def verify_token(token: str, expected_type: str = "access") -> TokenData:
    """Decode and verify a JWT token. Returns token payload data if valid, raises jwt.PyJWTError on failure."""
    payload = jwt.decode(
        token,
        settings.security.jwt_secret,
        algorithms=[settings.security.jwt_algorithm]
    )

    token_type = payload.get("type")
    if token_type != expected_type:
        raise jwt.InvalidTokenError(f"Token type mismatch: expected {expected_type}, got {token_type}")

    device_id = payload.get("sub")
    if not device_id:
        raise jwt.InvalidTokenError("Missing token subject (device_id)")

    scopes = payload.get("scopes", [])
    return TokenData(device_id=device_id, scopes=scopes)
