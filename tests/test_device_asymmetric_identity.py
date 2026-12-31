"""mobile/IMPLEMENTATION_TRACKER.md M0: asymmetric device identity.

Replaces the shared device_key secret (server generates it, client must
store and present the SAME raw value forever — a leak from either side lets
an attacker impersonate the device indefinitely) with a real challenge/
response protocol: the client holds a non-exportable Keystore private key,
the server only ever sees the public half, and proves-possession happens by
signing a fresh single-use nonce per auth. Nothing secret ever crosses the
wire or sits in the database.

These tests exercise the real cryptography.hazmat EC signing/verification
(generating an actual keypair in Python to stand in for what the mobile
Keystore would produce) and the real database, matching this repo's
established pattern for security-relevant endpoints (call the FastAPI
handler functions directly with a real AsyncSession, no HTTP TestClient).
"""
from __future__ import annotations

import base64
import datetime
import sys
import uuid
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))
sys.path.append(str(ROOT_DIR / "backend"))

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa

from apps.api.main import (  # noqa: E402
    AuthRequest,
    ChallengeRequest,
    PairRequest,
    authenticate_device,
    create_device_challenge,
    pair_device,
)
from friday_core.database import (  # noqa: E402
    Device,
    DeviceChallenge,
    PairingCode,
    RefreshToken,
    async_session_maker,
    run_db_sync,
)
from friday_core.security import (  # noqa: E402
    generate_challenge_nonce,
    verify_device_signature,
)
from fastapi import HTTPException
from sqlalchemy import delete


# ── fixtures / helpers ───────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def clean_db():
    async def _clean():
        async with async_session_maker() as s:
            await s.execute(delete(RefreshToken))
            await s.execute(delete(DeviceChallenge))
            await s.execute(delete(Device))
            await s.execute(delete(PairingCode))
            await s.commit()
    run_db_sync(_clean())
    yield
    run_db_sync(_clean())


def _gen_keypair():
    private_key = ec.generate_private_key(ec.SECP256R1())
    public_pem = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode("utf-8")
    return private_key, public_pem


def _sign(private_key, nonce: str) -> str:
    signature = private_key.sign(nonce.encode("utf-8"), ec.ECDSA(hashes.SHA256()))
    return base64.b64encode(signature).decode("ascii")


async def _seed_pairing_code(code: str = "FR-000001", scopes=None) -> uuid.UUID:
    device_id = uuid.uuid4()
    async with async_session_maker() as s:
        s.add(PairingCode(
            code=code,
            device_id=device_id,
            device_name="test device",
            scopes=scopes or ["chat", "voice"],
            expires_at=datetime.datetime.utcnow() + datetime.timedelta(minutes=5),
        ))
        await s.commit()
    return device_id


async def _run(coro):
    return await coro


def run(coro):
    return run_db_sync(coro)


# ── verify_device_signature: pure crypto correctness ────────────────────

def test_verify_device_signature_accepts_a_valid_signature():
    priv, pub_pem = _gen_keypair()
    nonce = generate_challenge_nonce()
    sig = _sign(priv, nonce)
    assert verify_device_signature(pub_pem, nonce, sig) is True


def test_verify_device_signature_rejects_signature_from_the_wrong_key():
    priv_a, _ = _gen_keypair()
    _, pub_pem_b = _gen_keypair()
    nonce = generate_challenge_nonce()
    sig = _sign(priv_a, nonce)
    assert verify_device_signature(pub_pem_b, nonce, sig) is False


def test_verify_device_signature_rejects_a_tampered_nonce():
    priv, pub_pem = _gen_keypair()
    sig = _sign(priv, "original-nonce")
    assert verify_device_signature(pub_pem, "different-nonce", sig) is False


def test_verify_device_signature_rejects_garbage_signature():
    _, pub_pem = _gen_keypair()
    assert verify_device_signature(pub_pem, "some-nonce", "not-valid-base64!!!") is False
    assert verify_device_signature(pub_pem, "some-nonce", base64.b64encode(b"garbage").decode()) is False


def test_verify_device_signature_rejects_malformed_public_key_pem():
    assert verify_device_signature("not a pem key", "nonce", "c2ln") is False
    assert verify_device_signature("", "nonce", "c2ln") is False


def test_verify_device_signature_rejects_a_non_ec_public_key():
    """An RSA key must not be silently accepted — the verify() call itself
    would raise for a mismatched key type; confirm that's handled as a
    clean rejection, not an unhandled exception."""
    rsa_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    rsa_pub_pem = rsa_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode("utf-8")
    assert verify_device_signature(rsa_pub_pem, "nonce", "c2ln") is False


# ── full pairing + challenge + auth round trip ──────────────────────────

def test_public_key_pairing_stores_no_secret_and_returns_none_for_device_key():
    device_id = run(_seed_pairing_code("FR-100001"))
    _, pub_pem = _gen_keypair()

    async def go():
        async with async_session_maker() as s:
            resp = await pair_device(
                PairRequest(code="FR-100001", device_name="pixel", public_key=pub_pem), db=s
            )
            return resp

    resp = run(go())
    assert resp.device_id == device_id
    assert resp.device_key is None

    async def fetch():
        async with async_session_maker() as s:
            from sqlalchemy import select
            r = await s.execute(select(Device).where(Device.id == device_id))
            return r.scalar_one()

    device = run(fetch())
    assert device.public_key == pub_pem
    assert device.device_key is None


def test_full_round_trip_challenge_sign_and_authenticate():
    device_id = run(_seed_pairing_code("FR-100002"))
    priv, pub_pem = _gen_keypair()

    async def pair():
        async with async_session_maker() as s:
            return await pair_device(
                PairRequest(code="FR-100002", device_name="pixel", public_key=pub_pem), db=s
            )
    run(pair())

    async def challenge():
        async with async_session_maker() as s:
            return await create_device_challenge(ChallengeRequest(device_id=device_id), db=s)
    ch = run(challenge())
    assert ch.nonce
    signature = _sign(priv, ch.nonce)

    async def auth():
        async with async_session_maker() as s:
            return await authenticate_device(
                AuthRequest(device_id=device_id, challenge_id=ch.challenge_id, signature=signature),
                db=s,
            )
    tokens = run(auth())
    assert tokens.access_token
    assert tokens.refresh_token


def test_a_used_challenge_cannot_be_replayed():
    device_id = run(_seed_pairing_code("FR-100003"))
    priv, pub_pem = _gen_keypair()

    async def setup():
        async with async_session_maker() as s:
            await pair_device(PairRequest(code="FR-100003", device_name="d", public_key=pub_pem), db=s)
            return await create_device_challenge(ChallengeRequest(device_id=device_id), db=s)
    ch = run(setup())
    signature = _sign(priv, ch.nonce)

    async def auth_once():
        async with async_session_maker() as s:
            return await authenticate_device(
                AuthRequest(device_id=device_id, challenge_id=ch.challenge_id, signature=signature), db=s,
            )
    run(auth_once())  # first use succeeds

    async def auth_again():
        async with async_session_maker() as s:
            with pytest.raises(HTTPException) as exc_info:
                await authenticate_device(
                    AuthRequest(device_id=device_id, challenge_id=ch.challenge_id, signature=signature), db=s,
                )
            return exc_info.value
    err = run(auth_again())
    assert err.status_code == 401
    assert "used" in err.detail.lower() or "expired" in err.detail.lower() or "not found" in err.detail.lower()


def test_wrong_signature_is_rejected():
    device_id = run(_seed_pairing_code("FR-100004"))
    _, pub_pem = _gen_keypair()
    other_priv, _ = _gen_keypair()  # signs with a DIFFERENT private key

    async def setup():
        async with async_session_maker() as s:
            await pair_device(PairRequest(code="FR-100004", device_name="d", public_key=pub_pem), db=s)
            return await create_device_challenge(ChallengeRequest(device_id=device_id), db=s)
    ch = run(setup())
    bad_signature = _sign(other_priv, ch.nonce)

    async def auth():
        async with async_session_maker() as s:
            with pytest.raises(HTTPException) as exc_info:
                await authenticate_device(
                    AuthRequest(device_id=device_id, challenge_id=ch.challenge_id, signature=bad_signature),
                    db=s,
                )
            return exc_info.value
    err = run(auth())
    assert err.status_code == 401


def test_expired_challenge_is_rejected():
    device_id = run(_seed_pairing_code("FR-100005"))
    priv, pub_pem = _gen_keypair()

    async def setup():
        async with async_session_maker() as s:
            await pair_device(PairRequest(code="FR-100005", device_name="d", public_key=pub_pem), db=s)
            ch = DeviceChallenge(
                device_id=device_id,
                nonce="an-expired-nonce",
                expires_at=datetime.datetime.utcnow() - datetime.timedelta(seconds=1),
            )
            s.add(ch)
            await s.commit()
            return ch.id
    challenge_id = run(setup())
    signature = _sign(priv, "an-expired-nonce")

    async def auth():
        async with async_session_maker() as s:
            with pytest.raises(HTTPException) as exc_info:
                await authenticate_device(
                    AuthRequest(device_id=device_id, challenge_id=challenge_id, signature=signature), db=s,
                )
            return exc_info.value
    err = run(auth())
    assert err.status_code == 401


def test_challenge_request_for_device_without_public_key_is_rejected():
    """A legacy (shared-secret) device has no public_key on file — it must
    not be possible to request an asymmetric challenge for it."""
    device_id = run(_seed_pairing_code("FR-100006"))

    async def pair_legacy():
        async with async_session_maker() as s:
            return await pair_device(PairRequest(code="FR-100006", device_name="d"), db=s)
    resp = run(pair_legacy())
    assert resp.device_key is not None  # confirms the legacy path was taken

    async def challenge():
        async with async_session_maker() as s:
            with pytest.raises(HTTPException) as exc_info:
                await create_device_challenge(ChallengeRequest(device_id=device_id), db=s)
            return exc_info.value
    err = run(challenge())
    assert err.status_code == 401


def test_challenge_request_for_unknown_device_is_rejected():
    async def challenge():
        async with async_session_maker() as s:
            with pytest.raises(HTTPException) as exc_info:
                await create_device_challenge(ChallengeRequest(device_id=uuid.uuid4()), db=s)
            return exc_info.value
    err = run(challenge())
    assert err.status_code == 401


# ── legacy shared-secret path still works (regression) ──────────────────

def test_legacy_device_key_pairing_and_auth_still_works():
    device_id = run(_seed_pairing_code("FR-100007"))

    async def pair():
        async with async_session_maker() as s:
            return await pair_device(PairRequest(code="FR-100007", device_name="d"), db=s)
    resp = run(pair())
    assert resp.device_key is not None

    async def auth():
        async with async_session_maker() as s:
            return await authenticate_device(
                AuthRequest(device_id=device_id, device_key=resp.device_key), db=s,
            )
    tokens = run(auth())
    assert tokens.access_token


def test_auth_with_neither_device_key_nor_challenge_is_a_bad_request():
    device_id = run(_seed_pairing_code("FR-100008"))
    run(_pair_legacy("FR-100008"))

    async def auth():
        async with async_session_maker() as s:
            with pytest.raises(HTTPException) as exc_info:
                await authenticate_device(AuthRequest(device_id=device_id), db=s)
            return exc_info.value
    err = run(auth())
    assert err.status_code == 400


async def _pair_legacy(code: str):
    async with async_session_maker() as s:
        await pair_device(PairRequest(code=code, device_name="d"), db=s)
