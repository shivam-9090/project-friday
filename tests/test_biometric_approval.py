"""mobile/IMPLEMENTATION_TRACKER.md M4: payload-bound BiometricPrompt
approval for R2/R3 actions.

Unlike /api/confirmations (a local-operator tap-to-approve, trusted only
because it requires loopback/Tailscale network access), /device/approvals/*
are device-authenticated (JWT) AND require a signature from the phone's own
Keystore private key over the exact (approval_id, tool_name, arguments)
tuple — proof the phone's owner biometrically approved *this* action, not
just any action from a trusted network position.

Same established pattern as the other device-crypto test files: real EC
keypairs via cryptography.hazmat, FastAPI handler functions called directly
with a real AsyncSession, no HTTP TestClient.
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
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi import HTTPException
from sqlalchemy import delete

from apps.api.main import (  # noqa: E402
    SignedApprovalRequest,
    approve_signed,
    list_pending_approvals,
    reject_signed,
)
from friday_core.database import (  # noqa: E402
    Device,
    ExecutionApproval,
    PendingConfirmation,
    async_session_maker,
    run_db_sync,
)
from friday_core.security import (  # noqa: E402
    TokenData,
    approval_payload_string,
    create_access_token,
    verify_token,
)


@pytest.fixture(autouse=True)
def clean_db():
    async def _clean():
        async with async_session_maker() as s:
            await s.execute(delete(ExecutionApproval))
            await s.execute(delete(PendingConfirmation))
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
            scopes=["chat", "voice"],
        ))
        await s.commit()
    return device_id


async def _seed_approval(device_id: uuid.UUID, tool_name="send_email", arguments=None, expires_in_secs=300) -> uuid.UUID:
    approval_id = uuid.uuid4()
    async with async_session_maker() as s:
        s.add(ExecutionApproval(
            id=approval_id,
            device_id=device_id,
            tool_name=tool_name,
            arguments=arguments or {"to": "a@b.com"},
            risk_level="R2",
            expires_at=datetime.datetime.utcnow() + datetime.timedelta(seconds=expires_in_secs),
        ))
        await s.commit()
    return approval_id



async def _seed_pending_confirmation(tool_name="phone_call", arguments=None) -> uuid.UUID:
    approval_id = uuid.uuid4()
    async with async_session_maker() as s:
        s.add(PendingConfirmation(
            id=approval_id,
            tool_name=tool_name,
            args=arguments or {"number": "+15551234567"},
            expires_at=datetime.datetime.utcnow() + datetime.timedelta(minutes=5),
        ))
        await s.commit()
    return approval_id

def _token_for(device_id: uuid.UUID) -> TokenData:
    access = create_access_token(str(device_id), ["chat", "voice"])
    return verify_token(access, expected_type="access")


def _sign(private_key, approval_id, tool_name, arguments) -> str:
    payload = approval_payload_string(str(approval_id), tool_name, arguments)
    signature = private_key.sign(payload.encode("utf-8"), ec.ECDSA(hashes.SHA256()))
    return base64.b64encode(signature).decode("ascii")


# ── list ──────────────────────────────────────────────────────────────────

def test_list_pending_approvals_only_returns_the_authenticated_devices_own():
    priv, pub = _gen_keypair()
    device_id = run(_seed_device(pub))
    other_priv, other_pub = _gen_keypair()
    other_device_id = run(_seed_device(other_pub))

    run(_seed_approval(device_id, tool_name="send_email"))
    run(_seed_approval(other_device_id, tool_name="delete_file"))

    async def go():
        async with async_session_maker() as s:
            return await list_pending_approvals(current_device=_token_for(device_id), db=s)
    approvals = run(go())

    assert len(approvals) == 1
    assert approvals[0].tool_name == "send_email"
    assert approvals[0].payload_to_sign.startswith(str(approvals[0].id))


def test_pending_tool_confirmation_is_claimed_and_exposed_to_the_phone():
    _, pub = _gen_keypair()
    device_id = run(_seed_device(pub))
    confirmation_id = run(_seed_pending_confirmation())

    async def go():
        async with async_session_maker() as s:
            return await list_pending_approvals(current_device=_token_for(device_id), db=s)
    approvals = run(go())

    assert [item.id for item in approvals] == [confirmation_id]
    async def fetch():
        async with async_session_maker() as s:
            return await s.get(PendingConfirmation, confirmation_id)
    assert run(fetch()).device_id == device_id


def test_phone_biometric_decision_updates_the_executor_confirmation_token():
    private_key, pub = _gen_keypair()
    device_id = run(_seed_device(pub))
    confirmation_id = run(_seed_pending_confirmation(arguments={"number": "+15550001111"}))

    async def materialize():
        async with async_session_maker() as s:
            await list_pending_approvals(current_device=_token_for(device_id), db=s)
    run(materialize())
    signature = _sign(private_key, confirmation_id, "phone_call", {"number": "+15550001111"})

    async def approve():
        async with async_session_maker() as s:
            return await approve_signed(
                confirmation_id, SignedApprovalRequest(signature=signature),
                current_device=_token_for(device_id), db=s,
            )
    assert run(approve()) == {"status": "approved"}

    async def fetch():
        async with async_session_maker() as s:
            return await s.get(PendingConfirmation, confirmation_id)
    assert run(fetch()).status == "approved"


# ── approve ───────────────────────────────────────────────────────────────

def test_valid_signature_approves_the_action():
    priv, pub = _gen_keypair()
    device_id = run(_seed_device(pub))
    approval_id = run(_seed_approval(device_id, tool_name="send_email", arguments={"to": "boss@work.com"}))
    signature = _sign(priv, approval_id, "send_email", {"to": "boss@work.com"})

    async def go():
        async with async_session_maker() as s:
            return await approve_signed(
                approval_id, SignedApprovalRequest(signature=signature),
                current_device=_token_for(device_id), db=s,
            )
    result = run(go())
    assert result == {"status": "approved"}

    async def fetch():
        async with async_session_maker() as s:
            return await s.get(ExecutionApproval, approval_id)
    row = run(fetch())
    assert row.status == "approved"
    assert row.decision_source == "phone_biometric"
    assert row.decided_at is not None


def test_signature_from_the_wrong_key_is_rejected():
    priv, pub = _gen_keypair()
    other_priv, _ = _gen_keypair()
    device_id = run(_seed_device(pub))
    approval_id = run(_seed_approval(device_id))
    bad_signature = _sign(other_priv, approval_id, "send_email", {"to": "a@b.com"})

    async def go():
        async with async_session_maker() as s:
            with pytest.raises(HTTPException) as exc_info:
                await approve_signed(
                    approval_id, SignedApprovalRequest(signature=bad_signature),
                    current_device=_token_for(device_id), db=s,
                )
            return exc_info.value
    err = run(go())
    assert err.status_code == 401

    async def fetch():
        async with async_session_maker() as s:
            return await s.get(ExecutionApproval, approval_id)
    assert run(fetch()).status == "pending"


def test_a_signature_over_different_arguments_does_not_approve_a_tampered_payload():
    """The classic confused-deputy case: the phone approved sending an
    email to A, the signature must not also validate for a request that
    was silently changed to send to B."""
    priv, pub = _gen_keypair()
    device_id = run(_seed_device(pub))
    approval_id = run(_seed_approval(device_id, arguments={"to": "a@b.com"}))
    # Signs the ORIGINAL arguments...
    signature = _sign(priv, approval_id, "send_email", {"to": "a@b.com"})

    async def tamper():
        async with async_session_maker() as s:
            row = await s.get(ExecutionApproval, approval_id)
            row.arguments = {"to": "attacker@evil.com"}
            await s.commit()
    run(tamper())

    async def go():
        async with async_session_maker() as s:
            with pytest.raises(HTTPException) as exc_info:
                await approve_signed(
                    approval_id, SignedApprovalRequest(signature=signature),
                    current_device=_token_for(device_id), db=s,
                )
            return exc_info.value
    err = run(go())
    assert err.status_code == 401


def test_cannot_approve_another_devices_pending_approval():
    _, pub_a = _gen_keypair()
    device_a = run(_seed_device(pub_a))
    priv_b, pub_b = _gen_keypair()
    device_b = run(_seed_device(pub_b))
    approval_id = run(_seed_approval(device_a))
    signature = _sign(priv_b, approval_id, "send_email", {"to": "a@b.com"})

    async def go():
        async with async_session_maker() as s:
            with pytest.raises(HTTPException) as exc_info:
                await approve_signed(
                    approval_id, SignedApprovalRequest(signature=signature),
                    current_device=_token_for(device_b), db=s,
                )
            return exc_info.value
    err = run(go())
    assert err.status_code == 404  # looks like "not found", not "forbidden"


def test_expired_approval_cannot_be_approved():
    priv, pub = _gen_keypair()
    device_id = run(_seed_device(pub))
    approval_id = run(_seed_approval(device_id, expires_in_secs=-10))
    signature = _sign(priv, approval_id, "send_email", {"to": "a@b.com"})

    async def go():
        async with async_session_maker() as s:
            with pytest.raises(HTTPException) as exc_info:
                await approve_signed(
                    approval_id, SignedApprovalRequest(signature=signature),
                    current_device=_token_for(device_id), db=s,
                )
            return exc_info.value
    err = run(go())
    assert err.status_code == 400


def test_already_decided_approval_cannot_be_approved_again():
    priv, pub = _gen_keypair()
    device_id = run(_seed_device(pub))
    approval_id = run(_seed_approval(device_id))
    signature = _sign(priv, approval_id, "send_email", {"to": "a@b.com"})

    async def approve_once():
        async with async_session_maker() as s:
            await approve_signed(
                approval_id, SignedApprovalRequest(signature=signature),
                current_device=_token_for(device_id), db=s,
            )
    run(approve_once())

    async def approve_again():
        async with async_session_maker() as s:
            with pytest.raises(HTTPException) as exc_info:
                await approve_signed(
                    approval_id, SignedApprovalRequest(signature=signature),
                    current_device=_token_for(device_id), db=s,
                )
            return exc_info.value
    err = run(approve_again())
    assert err.status_code == 400


# ── reject ────────────────────────────────────────────────────────────────

def test_reject_does_not_require_a_signature():
    _, pub = _gen_keypair()
    device_id = run(_seed_device(pub))
    approval_id = run(_seed_approval(device_id))

    async def go():
        async with async_session_maker() as s:
            return await reject_signed(approval_id, current_device=_token_for(device_id), db=s)
    result = run(go())
    assert result == {"status": "rejected"}

    async def fetch():
        async with async_session_maker() as s:
            return await s.get(ExecutionApproval, approval_id)
    row = run(fetch())
    assert row.status == "rejected"
    assert row.decision_source == "phone_biometric"
