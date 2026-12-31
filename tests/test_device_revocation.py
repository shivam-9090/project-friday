"""mobile/IMPLEMENTATION_TRACKER.md M0: per-device revoke/list controls and
lost-phone response.

`GET /devices` and `POST /devices/{device_id}/revoke` are local-operator
endpoints (protected by the global loopback/Tailscale middleware only, not
per-device JWT auth) — revoking a lost device is an action the owner takes
from a DIFFERENT, trusted machine, not from the device being revoked.

Same established pattern as tests/test_device_asymmetric_identity.py: call
the FastAPI handler functions directly with a real AsyncSession against the
real database.
"""
from __future__ import annotations

import datetime
import sys
import uuid
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))
sys.path.append(str(ROOT_DIR / "backend"))

import pytest
from fastapi import HTTPException
from sqlalchemy import delete

from apps.api.main import (  # noqa: E402
    AuthRequest,
    PairRequest,
    authenticate_device,
    list_devices,
    pair_device,
    revoke_device,
)
from friday_core.database import (  # noqa: E402
    Device,
    DeviceChallenge,
    PairingCode,
    RefreshToken,
    async_session_maker,
    run_db_sync,
)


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


def run(coro):
    return run_db_sync(coro)


async def _seed_pairing_code(code: str, scopes=None) -> uuid.UUID:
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


async def _pair_legacy(code: str, device_id: uuid.UUID):
    async with async_session_maker() as s:
        resp = await pair_device(PairRequest(code=code, device_name="legacy device"), db=s)
        return resp


def _pair_legacy_sync(code: str) -> uuid.UUID:
    device_id = run(_seed_pairing_code(code))
    run(_pair_legacy(code, device_id))
    return device_id


# ── list ──────────────────────────────────────────────────────────────────

def test_list_devices_reports_auth_method_for_legacy_and_asymmetric():
    legacy_id = _pair_legacy_sync("FR-200001")

    device_id = run(_seed_pairing_code("FR-200002"))

    async def pair_asym():
        async with async_session_maker() as s:
            await pair_device(
                PairRequest(code="FR-200002", device_name="pixel", public_key="-----BEGIN PUBLIC KEY-----\nzz\n-----END PUBLIC KEY-----\n"),
                db=s,
            )
    run(pair_asym())

    async def go():
        async with async_session_maker() as s:
            return await list_devices(db=s)
    devices = run(go())

    by_id = {d.id: d for d in devices}
    assert by_id[legacy_id].auth_method == "legacy"
    assert by_id[device_id].auth_method == "asymmetric"
    assert by_id[legacy_id].is_active is True
    assert by_id[device_id].is_active is True


def test_list_devices_orders_newest_paired_first():
    first_id = _pair_legacy_sync("FR-200003")
    second_id = _pair_legacy_sync("FR-200004")

    async def go():
        async with async_session_maker() as s:
            return await list_devices(db=s)
    devices = run(go())

    ids = [d.id for d in devices]
    assert ids.index(second_id) < ids.index(first_id)


# ── revoke ────────────────────────────────────────────────────────────────

def test_revoke_deactivates_device_and_revokes_its_refresh_tokens():
    device_id = run(_seed_pairing_code("FR-200006"))

    async def pair_and_auth():
        async with async_session_maker() as s:
            resp = await pair_device(PairRequest(code="FR-200006", device_name="d"), db=s)
            return await authenticate_device(
                AuthRequest(device_id=device_id, device_key=resp.device_key), db=s,
            )
    run(pair_and_auth())

    async def revoke():
        async with async_session_maker() as s:
            return await revoke_device(device_id, db=s)
    result = run(revoke())

    assert result.device_id == device_id
    assert result.revoked is True
    assert result.refresh_tokens_revoked >= 1

    async def fetch():
        async with async_session_maker() as s:
            from sqlalchemy import select as _select
            r = await s.execute(_select(Device).where(Device.id == device_id))
            return r.scalar_one()
    device = run(fetch())
    assert device.is_active is False

    async def fetch_tokens():
        async with async_session_maker() as s:
            from sqlalchemy import select as _select
            r = await s.execute(_select(RefreshToken).where(RefreshToken.device_id == device_id))
            return r.scalars().all()
    tokens = run(fetch_tokens())
    assert all(t.revoked for t in tokens)


def test_revoke_is_idempotent_and_reports_zero_on_second_call():
    device_id = run(_seed_pairing_code("FR-200007"))

    async def pair_and_auth():
        async with async_session_maker() as s:
            resp = await pair_device(PairRequest(code="FR-200007", device_name="d"), db=s)
            await authenticate_device(
                AuthRequest(device_id=device_id, device_key=resp.device_key), db=s,
            )
    run(pair_and_auth())

    async def revoke():
        async with async_session_maker() as s:
            return await revoke_device(device_id, db=s)

    first = run(revoke())
    assert first.refresh_tokens_revoked >= 1

    second = run(revoke())
    assert second.revoked is True
    assert second.refresh_tokens_revoked == 0


def test_revoked_device_can_no_longer_authenticate():
    device_id = run(_seed_pairing_code("FR-200008"))

    async def pair():
        async with async_session_maker() as s:
            return await pair_device(PairRequest(code="FR-200008", device_name="d"), db=s)
    resp = run(pair())

    async def revoke():
        async with async_session_maker() as s:
            return await revoke_device(device_id, db=s)
    run(revoke())

    async def auth():
        async with async_session_maker() as s:
            with pytest.raises(HTTPException) as exc_info:
                await authenticate_device(
                    AuthRequest(device_id=device_id, device_key=resp.device_key), db=s,
                )
            return exc_info.value
    err = run(auth())
    assert err.status_code in (401, 403)


def test_revoke_unknown_device_is_404():
    async def revoke():
        async with async_session_maker() as s:
            with pytest.raises(HTTPException) as exc_info:
                await revoke_device(uuid.uuid4(), db=s)
            return exc_info.value
    err = run(revoke())
    assert err.status_code == 404
