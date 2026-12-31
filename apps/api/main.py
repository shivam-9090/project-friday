"""FRIDAY Control Plane API Server.

Handles device pairing, token generation, health endpoints, and Tailscale enforcement.
"""
from __future__ import annotations

import asyncio
import json
import datetime
import ipaddress
import secrets
import uuid
from contextlib import asynccontextmanager, suppress
from typing import List, Optional

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy import or_, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from friday_core.config import settings
from friday_core.database import (
    Device,
    DeviceChallenge,
    ExecutionApproval,
    LiveKitRoomKey,
    PairingCode,
    ProcessedTurn,
    RefreshToken,
    PendingConfirmation,
    BackgroundJob,
    get_db,
    init_db,
)
from friday_core.security import (
    approval_payload_string,
    create_access_token,
    create_refresh_token,
    generate_challenge_nonce,
    generate_pairing_code,
    normalize_pairing_code,
    generate_secure_token,
    hash_device_key,
    verify_approval_signature,
    verify_device_signature,
    verify_envelope_signature,
    verify_token,
    TokenData,
)

import collections
import logging
import os
from pathlib import Path

import re as _re

# Anything that looks like a credential in a log line. Access logs contain full
# request URLs and tracebacks can contain auth payloads, so scrub on the way out
# rather than trusting every call site to be careful.
_SECRET_PATTERNS = (
    _re.compile(r"((?:token|access_token|refresh_token|api_key|password|secret)=)[^\s&\"']+", _re.I),
    _re.compile(r"(\"(?:token|access_token|refresh_token|password|secret)\"\s*:\s*\")[^\"]+", _re.I),
    _re.compile(r"\b(eyJ[A-Za-z0-9_-]{6,})\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+"),  # JWTs
)


def _redact_secrets(text: str) -> str:
    """Replace credential-looking substrings with a REDACTED marker."""
    for pattern in _SECRET_PATTERNS:
        if pattern.groups:
            text = pattern.sub(r"\1<REDACTED>", text)
        else:
            text = pattern.sub("<REDACTED>", text)
    return text


class DashboardLogHandler(logging.Handler):
    """Custom logging handler that writes logs to session-based files and
    maintains a thread-safe queue of recent logs for real-time streaming.

    Every record is passed through _redact_secrets first: these logs are written
    to observer/*.log AND streamed to the dashboard, so a leaked token here is a
    leaked token in two places.
    """
    def __init__(self, log_dir="observer"):
        super().__init__()
        root_dir = Path(__file__).resolve().parent.parent.parent
        self.log_dir = root_dir / log_dir
        os.makedirs(self.log_dir, exist_ok=True)

        # Generate session log file name
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = self.log_dir / f"session_{timestamp}.log"

        # In-memory buffer of recent logs
        self.recent_logs = collections.deque(maxlen=1000)
        self.listeners = []

        # Configure file logging
        self.file_writer = open(self.log_file, "a", encoding="utf-8", buffering=1) # line-buffered

    def emit(self, record):
        try:
            log_entry = _redact_secrets(self.format(record))
            timestamped_entry = f"[{datetime.datetime.now().isoformat()}] {log_entry}"

            # Write to file
            self.file_writer.write(timestamped_entry + "\n")

            # Add to recent logs
            self.recent_logs.append(timestamped_entry)

            # Notify listeners
            for listener_queue in list(self.listeners):
                try:
                    listener_queue.put_nowait(timestamped_entry)
                except Exception:
                    pass
        except Exception:
            self.handleError(record)

    def close(self):
        try:
            self.file_writer.close()
        except Exception:
            pass
        super().close()

dashboard_log_handler = DashboardLogHandler()
dashboard_log_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))

# Attach to root logger to capture ALL python logs
root_logger = logging.getLogger()
root_logger.addHandler(dashboard_log_handler)

# Also explicitly make sure uvicorn/friday loggers are piped
for logger_name in ("uvicorn", "uvicorn.error", "uvicorn.access", "baymax", "baymax.orchestrator"):
    logger_obj = logging.getLogger(logger_name)
    logger_obj.addHandler(dashboard_log_handler)


orchestrator = None
phone_hub = None

_LOCAL_HUD_DEVICE_ID = "00000000-0000-0000-0000-000000000000"


def _mobile_device_status() -> dict:
    """A snapshot of "is a real phone connected right now" for the desktop
    HUD to show — distinct from the desktop's own loopback connection to
    this same /ws endpoint (registered under the all-zero dummy id), which
    must not count as a phone being present."""
    if phone_hub is None:
        return {"type": "device_status", "connected": False, "device_count": 0}
    real_ids = [d for d in phone_hub.connected_device_ids() if d != _LOCAL_HUD_DEVICE_ID]
    return {"type": "device_status", "connected": bool(real_ids), "device_count": len(real_ids)}


def _addons():
    """The settings, and a not-yet-started add-on manager (None when switched off)."""
    from friday import config

    cfg = config.load()
    if os.getenv("FRIDAY_MCP", "on").lower() == "off" or not getattr(
            getattr(cfg, "mcp", None), "enabled", False):
        return cfg, None
    from friday.mcp_client import build_manager

    return cfg, build_manager(cfg)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize shared control-plane resources for the ASGI lifespan."""
    global orchestrator, phone_hub

    # Observability first: a turn served before this runs is a turn that
    # cannot be explained. This process serves WebSocket/API turns, so it
    # both PUBLISHES its own spans and reads everyone else's — installing
    # only the reader (which is what the first version did) left every
    # API-served turn invisible to the very viewer this process hosts.
    try:
        from friday_core.observability import install as install_invariants
        from friday_core.observability.sink import install as install_sink

        install_invariants()
        install_sink()
    except Exception as exc:  # noqa: BLE001 — never block startup
        logger.warning(f"observability not fully installed: {exc}")

    await init_db()

    from friday_core.phone_hub import FastAPIPhoneHub
    phone_hub = FastAPIPhoneHub()

    # P1.1.3 / DECISION-4: attach to the authoritative runtime rather than
    # constructing a third brain. Within a process the first installer wins;
    # everyone else shares it.
    from friday_core.orchestrator import ConversationOrchestrator
    from friday_core.realtime.runtime import (
        install as install_runtime, runtime as shared_runtime)

    addons = None
    orchestrator = shared_runtime()
    if orchestrator is None:
        # Conversations run in THIS process, so the add-ons have to be connected
        # here. When only the desktop process had them, she could list 87 add-on
        # tools at boot and use none of them in a real turn.
        cfg, addons = _addons()
        orchestrator = install_runtime(
            ConversationOrchestrator(cfg=cfg, phone=phone_hub, mcp=addons))
        if addons is not None:
            addons.start_in_background()

    try:
        yield
    finally:
        from friday_core.event_bus import event_bus
        try:
            if orchestrator is not None:
                await orchestrator.aclose()
            if addons is not None:
                addons.shutdown()
        finally:
            try:
                await event_bus.close()
            finally:
                # Do not retain stale runtime objects if this app instance is
                # stopped and later restarted in the same interpreter.
                #
                # The process-global runtime must be cleared too. It outlives
                # this module's own globals by design (that is how transports
                # share one brain), so leaving it set means a second lifespan
                # would attach to an orchestrator that has already been
                # aclose()d — a shared singleton that survives shutdown is
                # worse than no singleton.
                from friday_core.realtime.runtime import reset as reset_runtime

                reset_runtime()
                orchestrator = None
                phone_hub = None


app = FastAPI(
    title="FRIDAY API Server",
    description="Control plane for Project Friday device pairing and synchronization",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"https?://(localhost|127\.0\.0\.1|.*\.ts\.net)(:\d+)?",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Who may talk to this server ────────────────────────────────────────────

def _is_this_computer(request: Request) -> bool:
    """True only for a program on this computer. A phone that comes in through
    `tailscale serve` also connects from loopback, but uvicorn then reports the
    address from X-Forwarded-For, so it does not count as local."""
    try:
        return ipaddress.ip_address(request.client.host).is_loopback
    except (AttributeError, ValueError):
        return False


def _is_our_hostname(host: str) -> bool:
    """A web page can point its own domain at 127.0.0.1 (DNS rebinding) and then
    talk to us from the browser as if it were local. Its Host header still
    carries that domain, so accept only the names this server really has."""
    name = host.strip().lower()
    name = name[1:].split("]")[0] if name.startswith("[") else name.split(":")[0]
    if name == "localhost" or name.endswith(".ts.net"):
        return True
    try:
        ip = ipaddress.ip_address(name)
    except ValueError:
        return False
    return ip.is_loopback or ip in ipaddress.ip_network("100.64.0.0/10")


# ── Middleware: Tailscale IP Enforcement ───────────────────────────────────

@app.middleware("http")
async def enforce_tailscale_only(request: Request, call_next):
    # Skip enforcement if allowed in settings (development override)
    if settings.allow_non_tailscale:
        return await call_next(request)

    if not _is_our_hostname(request.headers.get("host", "")):
        return JSONResponse(
            status_code=status.HTTP_403_FORBIDDEN,
            content={"detail": "Forbidden: Unknown host name."}
        )

    # Health endpoints are usually hit by local process checks on 127.0.0.1
    client_host = request.client.host if request.client else None
    if not client_host:
        return JSONResponse(
            status_code=status.HTTP_403_FORBIDDEN,
            content={"detail": "Forbidden: Unable to verify client IP source."}
        )

    try:
        client_ip = ipaddress.ip_address(client_host)
        tailscale_net = ipaddress.ip_network("100.64.0.0/10")

        # Connection must be local loopback or within Tailscale's private subnet
        if not (client_ip.is_loopback or client_ip in tailscale_net):
            return JSONResponse(
                status_code=status.HTTP_403_FORBIDDEN,
                content={"detail": "Forbidden: Connections allowed from local loopback or Tailscale only."}
            )
    except ValueError:
        return JSONResponse(
            status_code=status.HTTP_403_FORBIDDEN,
            content={"detail": "Forbidden: Invalid client IP format."}
        )

    # If we get here, connection is loopback or Tailscale
    try:
        return await call_next(request)
    except Exception:
        # Log exception first
        import traceback
        traceback.print_exc()
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal Server Error"}
        )


# ── Schemas ────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    timestamp: datetime.datetime
    database: str
    redis: str


class PairingCodeResponse(BaseModel):
    code: str
    expires_at: datetime.datetime
    scopes: List[str]


class PairRequest(BaseModel):
    code: str
    device_name: str
    # New asymmetric flow: the client generates a non-exportable Keystore
    # keypair BEFORE pairing and sends only the public half here. Omit for
    # the legacy shared-secret flow (still supported for old clients).
    public_key: Optional[str] = None


class PairResponse(BaseModel):
    device_id: uuid.UUID
    # Only set for the legacy flow — a public_key pairing has nothing
    # secret to hand back; the client already holds the only secret (its
    # private key), which never leaves the device.
    device_key: Optional[str] = None
    name: str
    scopes: List[str]


class AuthRequest(BaseModel):
    device_id: uuid.UUID
    # Legacy shared-secret path.
    device_key: Optional[str] = None
    # New asymmetric path: sign the nonce from a prior /device/challenge
    # call with the device's private key and send the signature back.
    challenge_id: Optional[uuid.UUID] = None
    signature: Optional[str] = None


class ChallengeRequest(BaseModel):
    device_id: uuid.UUID


class ChallengeResponse(BaseModel):
    challenge_id: uuid.UUID
    nonce: str
    expires_at: datetime.datetime


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int


class RefreshRequest(BaseModel):
    refresh_token: str


class DeviceInfo(BaseModel):
    id: uuid.UUID
    name: str
    scopes: List[str]
    paired_at: datetime.datetime
    last_seen: datetime.datetime
    is_active: bool
    auth_method: str  # "asymmetric" if public_key is on file, else "legacy"


class RevokeResponse(BaseModel):
    device_id: uuid.UUID
    revoked: bool
    refresh_tokens_revoked: int


# ── Health Endpoints ───────────────────────────────────────────────────────

@app.get("/health/live", status_code=status.HTTP_200_OK)
async def health_live():
    return {"status": "alive"}


@app.get("/health/ready", response_model=HealthResponse)
async def health_ready(response: Response, db: AsyncSession = Depends(get_db)):
    db_status = "unhealthy"
    redis_status = "unhealthy"

    # 1. Test database connection
    try:
        from sqlalchemy import text
        await db.execute(text("SELECT 1"))
        db_status = "healthy"
    except Exception:
        pass

    # 2. Test redis connection
    try:
        import redis.asyncio as aioredis
        r = aioredis.from_url(settings.redis.url)
        if await r.ping():
            redis_status = "healthy"
    except Exception:
        pass

    overall_status = "healthy" if db_status == "healthy" and redis_status == "healthy" else "unhealthy"
    status_code = status.HTTP_200_OK if overall_status == "healthy" else status.HTTP_503_SERVICE_UNAVAILABLE
    response.status_code = status_code

    return HealthResponse(
        status=overall_status,
        timestamp=datetime.datetime.utcnow(),
        database=db_status,
        redis=redis_status
    )


# ── Pairing Endpoints ──────────────────────────────────────────────────────

@app.get("/device/pairing-code", response_model=PairingCodeResponse)
async def create_pairing_code(
    request: Request,
    scopes: str = "chat,voice",
    device_name: str = "Anonymous Device",
    db: AsyncSession = Depends(get_db)
):
    """Generates a temporary pairing code shown on local screen to pair new devices.

    Only for this computer: whoever can read the code can pair, so another
    machine on the same Tailscale network must not be able to ask for one.
    """
    if not settings.allow_non_tailscale and not _is_this_computer(request):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Ask for the pairing code on the computer that runs FRIDAY.",
        )
    code = generate_pairing_code()
    scope_list = [s.strip() for s in scopes.split(",") if s.strip()]
    expires_at = datetime.datetime.utcnow() + datetime.timedelta(seconds=settings.security.pairing_code_ttl_secs)

    new_code = PairingCode(
        code=code,
        device_name=device_name,
        scopes=scope_list,
        expires_at=expires_at
    )
    db.add(new_code)
    await db.commit()

    return PairingCodeResponse(
        code=code,
        expires_at=expires_at,
        scopes=scope_list
    )


@app.post("/device/pair", response_model=PairResponse)
async def pair_device(req: PairRequest, db: AsyncSession = Depends(get_db)):
    """Pairs a new device by exchanging a valid pairing code for a secure key."""
    # Find matching active code
    stmt = select(PairingCode).where(
        PairingCode.code == normalize_pairing_code(req.code),
        PairingCode.expires_at > datetime.datetime.utcnow(),
        PairingCode.is_used == False
    )
    res = await db.execute(stmt)
    pairing = res.scalar_one_or_none()

    if not pairing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid, expired, or already used pairing code."
        )

    if req.public_key:
        # New asymmetric flow: store only the public half. Nothing secret
        # is generated server-side or handed back — the client's private
        # key (already generated, Keystore-resident, non-exportable) is
        # the only credential, and it never crosses the wire.
        new_device = Device(
            id=pairing.device_id,
            name=req.device_name,
            public_key=req.public_key,
            scopes=pairing.scopes,
            is_active=True,
        )
        db.add(new_device)
        pairing.is_used = True
        await db.commit()
        return PairResponse(
            device_id=new_device.id,
            device_key=None,
            name=new_device.name,
            scopes=new_device.scopes,
        )

    # Legacy shared-secret flow.
    device_key = generate_secure_token()
    hashed_key = hash_device_key(device_key)

    new_device = Device(
        id=pairing.device_id,
        name=req.device_name,
        device_key=hashed_key,
        scopes=pairing.scopes,
        is_active=True
    )
    db.add(new_device)

    # Invalidate pairing code
    pairing.is_used = True
    await db.commit()

    return PairResponse(
        device_id=new_device.id,
        device_key=device_key,
        name=new_device.name,
        scopes=new_device.scopes
    )


# ── Authentication & Token Exchange ────────────────────────────────────────

@app.post("/device/challenge", response_model=ChallengeResponse)
async def create_device_challenge(req: ChallengeRequest, db: AsyncSession = Depends(get_db)):
    """Issue a single-use nonce for a public_key-paired device to sign,
    proving possession of the matching private key. Short-lived — long
    enough for one round trip, not long enough to be useful if intercepted
    (the nonce alone, unsigned, authenticates nothing)."""
    stmt = select(Device).where(Device.id == req.device_id, Device.is_active == True)
    res = await db.execute(stmt)
    device = res.scalar_one_or_none()
    if not device or not device.public_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Device not found, inactive, or not paired for asymmetric auth.",
        )

    nonce = generate_challenge_nonce()
    expires_at = datetime.datetime.utcnow() + datetime.timedelta(
        seconds=settings.security.pairing_code_ttl_secs
    )
    challenge = DeviceChallenge(device_id=device.id, nonce=nonce, expires_at=expires_at)
    db.add(challenge)
    await db.commit()
    return ChallengeResponse(challenge_id=challenge.id, nonce=nonce, expires_at=expires_at)


@app.post("/device/auth", response_model=TokenResponse)
async def authenticate_device(req: AuthRequest, db: AsyncSession = Depends(get_db)):
    """Exchange device credentials for Access and Refresh JWTs — either a
    legacy shared device_key, or (challenge_id, signature) proving
    possession of the private key matching the device's stored public_key."""
    stmt = select(Device).where(
        Device.id == req.device_id,
        Device.is_active == True
    )
    res = await db.execute(stmt)
    device = res.scalar_one_or_none()

    if not device:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Device not found or inactive."
        )

    if req.challenge_id is not None and req.signature is not None:
        if not device.public_key:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Device is not paired for asymmetric auth.",
            )
        c_stmt = select(DeviceChallenge).where(
            DeviceChallenge.id == req.challenge_id,
            DeviceChallenge.device_id == device.id,
        )
        c_res = await db.execute(c_stmt)
        challenge = c_res.scalar_one_or_none()
        if not challenge or challenge.used or challenge.expires_at < datetime.datetime.utcnow():
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Challenge not found, already used, or expired.",
            )
        if not verify_device_signature(device.public_key, challenge.nonce, req.signature):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid signature.",
            )
        # One-time use: a captured signature must not be replayable.
        challenge.used = True
    elif req.device_key is not None:
        if not device.device_key:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Device is not paired for shared-secret auth.",
            )
        hashed_input = hash_device_key(req.device_key)
        if hashed_input != device.device_key:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid device credentials."
            )
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide either device_key or (challenge_id, signature).",
        )

    # Issue tokens
    access_token = create_access_token(str(device.id), device.scopes)
    refresh_token = create_refresh_token(str(device.id))

    # Store refresh token (store hash of refresh token)
    hashed_refresh = hash_device_key(refresh_token)
    ref_expiry = datetime.datetime.utcnow() + datetime.timedelta(days=settings.security.refresh_token_expire_days)
    db_refresh = RefreshToken(
        token=hashed_refresh,
        device_id=device.id,
        expires_at=ref_expiry
    )
    db.add(db_refresh)

    # Update last seen
    device.last_seen = datetime.datetime.utcnow()
    await db.commit()

    return TokenResponse(
        access_token=access_token,
        refresh_token=refresh_token,
        expires_in=settings.security.access_token_expire_minutes * 60
    )


@app.post("/device/refresh", response_model=TokenResponse)
async def refresh_tokens(req: RefreshRequest, db: AsyncSession = Depends(get_db)):
    """Exchange a valid, active Refresh Token for new Access and Refresh Tokens."""
    try:
        verify_token(req.refresh_token, expected_type="refresh")
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid or expired refresh token: {e}"
        )

    # Query the stored token (using hashed input)
    hashed_input = hash_device_key(req.refresh_token)
    stmt = select(RefreshToken).where(
        RefreshToken.token == hashed_input,
        RefreshToken.expires_at > datetime.datetime.utcnow(),
        RefreshToken.revoked == False
    )
    res = await db.execute(stmt)
    db_token = res.scalar_one_or_none()

    if not db_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token is revoked, expired, or invalid."
        )

    # Get device info
    stmt_dev = select(Device).where(
        Device.id == db_token.device_id,
        Device.is_active == True
    )
    res_dev = await db.execute(stmt_dev)
    device = res_dev.scalar_one_or_none()

    if not device:
        raise HTTPException(
            status_code=status.HTTP_410_GONE,
            detail="Associated device is no longer active."
        )

    # Revoke old refresh token
    db_token.revoked = True

    # Generate new tokens
    new_access = create_access_token(str(device.id), device.scopes)
    new_refresh = create_refresh_token(str(device.id))

    # Save new refresh token (hashed)
    hashed_new_refresh = hash_device_key(new_refresh)
    ref_expiry = datetime.datetime.utcnow() + datetime.timedelta(days=settings.security.refresh_token_expire_days)
    new_db_refresh = RefreshToken(
        token=hashed_new_refresh,
        device_id=device.id,
        expires_at=ref_expiry
    )
    db.add(new_db_refresh)

    device.last_seen = datetime.datetime.utcnow()
    await db.commit()

    return TokenResponse(
        access_token=new_access,
        refresh_token=new_refresh,
        expires_in=settings.security.access_token_expire_minutes * 60
    )


@app.get("/devices", response_model=List[DeviceInfo])
async def list_devices(db: AsyncSession = Depends(get_db)):
    """Local-operator endpoint (loopback/Tailscale only, via the global
    middleware) — not device-authenticated, since the point is to manage
    devices from a DIFFERENT, trusted machine (e.g. after losing a phone)."""
    result = await db.execute(select(Device).order_by(Device.paired_at.desc()))
    devices = result.scalars().all()
    return [
        DeviceInfo(
            id=d.id,
            name=d.name,
            scopes=d.scopes or [],
            paired_at=d.paired_at,
            last_seen=d.last_seen,
            is_active=d.is_active,
            auth_method="asymmetric" if d.public_key else "legacy",
        )
        for d in devices
    ]


@app.post("/devices/{device_id}/revoke", response_model=RevokeResponse)
async def revoke_device(device_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    """Lost-phone response: deactivate the device and revoke all of its
    outstanding refresh tokens, so it can no longer mint new access tokens.
    Already-issued short-lived access tokens remain valid until their
    natural expiry — there is no access-token blocklist, which is a
    standard, accepted limitation of stateless JWTs, not a bug here."""
    result = await db.execute(select(Device).where(Device.id == device_id))
    device = result.scalar_one_or_none()
    if not device:
        raise HTTPException(status_code=404, detail="Device not found")

    device.is_active = False
    revoke_result = await db.execute(
        update(RefreshToken)
        .where(RefreshToken.device_id == device_id, RefreshToken.revoked == False)  # noqa: E712
        .values(revoked=True)
    )
    await db.commit()

    return RevokeResponse(
        device_id=device_id,
        revoked=True,
        refresh_tokens_revoked=revoke_result.rowcount or 0,
    )


# ── Tool Confirmation Endpoints ───────────────────────────────────────────

class ConfirmationResponse(BaseModel):
    id: uuid.UUID
    tool_name: str
    args: Optional[dict] = None
    status: str
    expires_at: datetime.datetime

@app.get("/api/confirmations", response_model=List[ConfirmationResponse])
async def list_confirmations(db: AsyncSession = Depends(get_db)):
    """List active pending confirmations."""
    stmt = select(PendingConfirmation).where(
        PendingConfirmation.status == "pending",
        PendingConfirmation.expires_at > datetime.datetime.utcnow()
    ).order_by(PendingConfirmation.created_at.desc())
    res = await db.execute(stmt)
    return res.scalars().all()

@app.post("/api/confirmations/{id}/approve")
async def approve_confirmation(id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    """Approve a pending tool confirmation request."""
    stmt = select(PendingConfirmation).where(PendingConfirmation.id == id)
    res = await db.execute(stmt)
    conf = res.scalar_one_or_none()
    if not conf:
        raise HTTPException(status_code=404, detail="Confirmation request not found")
    if conf.status != "pending":
        raise HTTPException(status_code=400, detail=f"Confirmation is in status '{conf.status}' and cannot be approved")
    if conf.expires_at < datetime.datetime.utcnow():
        conf.status = "expired"
        await db.commit()
        raise HTTPException(status_code=400, detail="Confirmation request has expired")

    conf.status = "approved"
    execution = await db.get(ExecutionApproval, conf.id)
    if execution is not None and execution.status == "pending":
        execution.status = "approved"
        execution.decided_at = datetime.datetime.utcnow()
        execution.decision_source = "dashboard"
    await db.commit()
    return {"status": "approved"}

@app.post("/api/confirmations/{id}/reject")
async def reject_confirmation(id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    """Reject/Cancel a pending tool confirmation request."""
    stmt = select(PendingConfirmation).where(PendingConfirmation.id == id)
    res = await db.execute(stmt)
    conf = res.scalar_one_or_none()
    if not conf:
        raise HTTPException(status_code=404, detail="Confirmation request not found")

    conf.status = "rejected"
    execution = await db.get(ExecutionApproval, conf.id)
    if execution is not None and execution.status == "pending":
        execution.status = "rejected"
        execution.decided_at = datetime.datetime.utcnow()
        execution.decision_source = "dashboard"
    await db.commit()
    return {"status": "rejected"}


from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

security_bearer = HTTPBearer()
security_bearer_optional = HTTPBearer(auto_error=False)


async def verify_dashboard_auth(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security_bearer_optional),
    token: Optional[str] = None
) -> TokenData:
    """Authentication dependency for the dashboard.
    Accepts EITHER:
    1. A valid JWT access token from the HTTP Authorization header or query param.
    2. The phone_token (shared token / API key) from the HTTP Authorization header or query param.
    """
    token_val = None
    if credentials:
        token_val = credentials.credentials
    if not token_val and token:
        token_val = token

    if not token_val:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication credentials (JWT token or API key) are required."
        )

    # 1. Check if token matches the configured phone token (shared API key)
    if token_val == settings.phone.token:
        return TokenData(device_id="00000000-0000-0000-0000-000000000000", scopes=["chat", "voice"])

    # 2. Try verifying as JWT access token
    try:
        return verify_token(token_val, expected_type="access")
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid or expired token: {e}"
        )


# ── Dashboard Endpoints ───────────────────────────────────────────────────

class MemoryCreateRequest(BaseModel):
    key: str
    value: str

class MemoryUpdateRequest(BaseModel):
    key: str
    value: str
    # Omitted fields preserve the current moderation state. Editing the text of
    # a candidate must never silently approve it.
    status: Optional[str] = None
    approved: Optional[bool] = None

class JobCreateRequest(BaseModel):
    topic: str

class NotificationQueueRequest(BaseModel):
    device_id: str
    text: str

@app.get("/dashboard", response_class=HTMLResponse)
async def get_dashboard():
    """Serves the rich dark-mode HTML control panel for the system dashboard."""
    import os
    dir_path = os.path.dirname(os.path.realpath(__file__))
    html_path = os.path.join(dir_path, "dashboard.html")
    with open(html_path, "r", encoding="utf-8") as f:
        content = f.read()
    return HTMLResponse(content=content)

# ── Black Box: trace viewer API (plan.exucation.md P0.6.1) ──────────────────
# friday-black-boc.md §5. The point of these endpoints is that a failed turn
# becomes diagnosable from the UI alone — no log file, no grep, no guessing
# which of three processes wrote the line you need. That was the actual cost
# of every incident on 2026-08-09.

@app.get("/api/traces")
async def list_traces(
    limit: int = 50,
    failed_only: bool = False,
    current_device: TokenData = Depends(verify_dashboard_auth),
):
    """Recent turns, newest first, each with its verdict already computed."""
    from friday_core.observability.analyzer import analyze
    from friday_core.observability.sink import shared_spans

    # shared_spans, not the local collector: voice turns are recorded in the
    # server.py process, not this one.
    spans = shared_spans()
    # ended_at (wall clock), not start_ns (monotonic): spans from the voice
    # process carry no meaningful monotonic value, so sorting by it put every
    # remote trace in the same place and the newest turn was never first.
    turns = sorted(
        [s for s in spans if s.name == "voice.turn"],
        key=lambda s: s.ended_at, reverse=True)[:max(1, min(limit, 500))]

    out = []
    for turn in turns:
        diagnosis = analyze(
            turn.trace_id, spans=[s for s in spans if s.trace_id == turn.trace_id])
        if failed_only and not diagnosis.failed:
            continue
        out.append({
            "trace_id": turn.trace_id,
            "outcome": turn.attributes.get("outcome", ""),
            "duration_ms": turn.duration_ms,
            "failed": diagnosis.failed,
            "code": diagnosis.primary_failure.code if diagnosis.primary_failure else None,
            "description": diagnosis.primary_failure.description if diagnosis.primary_failure else "",
            "component": diagnosis.responsible_component,
            "confidence": round(diagnosis.confidence, 2),
        })
    return {"traces": out}


@app.get("/api/traces/{trace_id}")
async def get_trace(
    trace_id: str,
    current_device: TokenData = Depends(verify_dashboard_auth),
):
    """One turn in full: every stage, its duration and status, plus the
    deterministic diagnosis and the explanation FRIDAY would give."""
    from friday_core.observability.analyzer import analyze
    from friday_core.observability.explain import explain
    from friday_core.observability.sink import shared_incidents, shared_spans

    spans = shared_spans(trace_id)
    if not spans:
        raise HTTPException(status_code=404, detail="unknown trace")

    diagnosis = analyze(trace_id, spans=spans)
    turn = next((s for s in spans if s.name == "voice.turn"), None)
    return {
        # Built here rather than via trace_summary(), which reads the LOCAL
        # collector and would return an empty trace for a voice turn.
        "summary": {
            "trace_id": trace_id,
            "span_count": len(spans),
            "total_ms": (turn.duration_ms if turn is not None
                         else max((s.duration_ms or 0 for s in spans), default=0)),
            "spans": [s.to_dict() for s in spans],
        },
        "diagnosis": diagnosis.to_dict(),
        # The deterministic wording — the viewer must never depend on the
        # model being up to explain a failure.
        "explanation": explain(diagnosis).text,
        "incidents": shared_incidents(trace_id),
    }


@app.get("/api/doctor")
async def get_doctor(
    limit: int = 100,
    current_device: TokenData = Depends(verify_dashboard_auth),
):
    """The `friday doctor` report, as structured data for the dashboard."""
    from friday_core.observability.doctor import (
        check_stage_from_traces, turn_stats)
    from friday_core.observability.sink import shared_spans

    spans = shared_spans()
    stages = [
        check_stage_from_traces("Audio in", "audio.capture", spans),
        check_stage_from_traces("STT", "stt.", spans),
        check_stage_from_traces("Brain", "llm.", spans),
        check_stage_from_traces("Tools", "tool.", spans),
        check_stage_from_traces("TTS", "tts.", spans),
        check_stage_from_traces("Audio out", "audio.playback", spans),
    ]
    stats = turn_stats(limit, spans=spans)

    # Microphone telemetry (P1.2.1). The device lives in the voice-loop
    # process, not this one, so the counters arrive on audio.capture spans
    # rather than from a local CaptureStream. `recreations` is the acceptance
    # number: it must be 0 across a conversation.
    mic = {"opens": None, "recreations": None, "dropped": None}
    for sp in reversed(spans):
        if sp.name == "audio.capture" and "mic_opens" in sp.attributes:
            mic = {"opens": sp.attributes.get("mic_opens"),
                   "recreations": sp.attributes.get("mic_recreations"),
                   "dropped": sp.attributes.get("mic_dropped")}
            break

    return {
        "microphone": mic,
        "components": [
            {"name": c.name, "status": c.status, "detail": c.detail}
            for c in stages
        ],
        "turns": {
            "total": stats.total,
            "successful": stats.successful,
            "ignored": stats.ignored,
            "failed": stats.failed,
            "p50_ms": round(stats.p50_ms, 1),
            "p95_ms": round(stats.p95_ms, 1),
            "top_failure": stats.top_failure.code if stats.top_failure else None,
            "top_failure_description": (
                stats.top_failure.description if stats.top_failure else ""),
            "top_failure_count": stats.top_failure_count,
            "top_failure_component": stats.top_failure_component,
        },
    }


@app.get("/api/internal-sense")
async def get_internal_sense(
    current_device: TokenData = Depends(verify_dashboard_auth),
):
    """FRIDAY's own body state (P3.2.1, `4th-talk.md` §4).

    Interpretation, not a metrics dump: which numbers matter, what they mean
    together, and what is causing the ones that look wrong. The GPU reading
    names the processes holding VRAM, which is the number that actually
    predicts a slow turn on this machine.
    """
    from friday_core import epistemics
    from friday_core.life.drives import evaluate
    from friday_core.life.interoception import sense

    report = sense().read()
    payload = report.as_dict()

    # Desired versus actual (P3.2.2). Deviations are shown with their proposed
    # corrections and whether they are worth interrupting for — most are not,
    # and a view that presented every one as an alert would be the monitoring
    # dashboard §3 is arguing against.
    try:
        deviations = evaluate(report, beliefs=epistemics.graph().beliefs(),
                              contradictions=epistemics.contradictions())
    except Exception:  # noqa: BLE001
        deviations = []
    payload["deviations"] = [d.as_dict() for d in deviations]
    payload["escalate"] = [d.as_dict() for d in deviations
                           if d.should_tell_the_user]

    # Who she is, and what she is measurably good at (P3.1.1, P3.2.3).
    try:
        from friday_core.life.capabilities import self_model
        from friday_core.life.identity import identity

        from friday_core.life.body import body

        payload["self"] = identity().state.as_dict()
        payload["capabilities"] = self_model().as_dict()
        payload["body"] = body().as_dict()

        from friday_core.life.capability_graph import graph as capability_graph
        from friday_core.life.clock import clock

        from friday_core.life.budget import budget
        from friday_core.life.entities import entities
        from friday_core.life.trust import trust

        payload["clock"] = clock().as_dict()
        payload["capability_graph"] = capability_graph().as_dict()
        payload["entities"] = entities().as_dict()
        payload["trust"] = trust().as_dict()
        # L7's budgets, observable as the plan requires: a limit nobody can
        # see is a limit that gets blamed on a bug.
        payload["budget"] = budget().as_dict()

        from friday_core.life.selfcare import selfcare

        payload["selfcare"] = selfcare().stats()
    except Exception:  # noqa: BLE001
        pass
    return payload


@app.get("/api/beliefs")
async def get_beliefs(
    current_device: TokenData = Depends(verify_dashboard_auth),
):
    """The epistemic ledger (P2.1.4, `5th.talk.md` §2).

    Every claim with WHAT / WHY / SOURCE / CONFIDENCE / AGE / AUTHORITY /
    CONTRADICTIONS / EXPIRY. Authority is rendered separately from confidence
    on purpose: a very confident inference is not a measurement, and a view
    that shows only the number invites exactly that confusion.
    """
    from friday_core import epistemics

    epistemics.scan()          # surface any new disagreements before rendering
    payload = epistemics.ledger().as_dict()
    payload["contradictions"] = [
        c.as_dict() for c in epistemics.contradictions().open_contradictions()]

    # What has been happening, as structure (Phase 2 Workstream C). The
    # ledger says what is believed; this says what caused it, which is the
    # question anyone reading a surprising belief asks next.
    from friday_core.cognition.bus import bus as cognitive_bus

    payload["events"] = [e.as_dict() for e in cognitive_bus().recent(limit=50)]
    payload["bus"] = cognitive_bus().stats()
    return payload


@app.get("/api/dashboard/status")
async def get_dashboard_status(
    current_device: TokenData = Depends(verify_dashboard_auth),
    db: AsyncSession = Depends(get_db)
):
    """Fetch real-time host stats and database counts."""
    import psutil
    from friday_core.database import StructuredMemory, BackgroundJob
    from sqlalchemy import func

    db_status = "unhealthy"
    redis_status = "unhealthy"
    mem_count = 0
    job_count = 0
    try:
        mem_count = int(await db.scalar(select(func.count(StructuredMemory.id))) or 0)
        job_count = int(await db.scalar(select(func.count(BackgroundJob.id))) or 0)
        db_status = "healthy"
    except Exception:
        pass

    redis_client = None
    try:
        import redis.asyncio as aioredis
        redis_client = aioredis.from_url(settings.redis.url)
        if await redis_client.ping():
            redis_status = "healthy"
    except Exception:
        pass
    finally:
        if redis_client is not None:
            await redis_client.aclose()

    overall = "healthy" if db_status == redis_status == "healthy" else "degraded"
    return {
        "status": overall,
        "cpu": psutil.cpu_percent(),
        "ram": psutil.virtual_memory().percent,
        "memories_count": mem_count,
        "jobs_count": job_count,
        "db": db_status,
        "redis": redis_status,
    }

@app.get("/api/dashboard/logs/stream")
async def stream_logs(
    token: Optional[str] = None,
    current_device: TokenData = Depends(verify_dashboard_auth)
):
    """Server-Sent Events (SSE) endpoint to stream real-time logs."""
    from fastapi.responses import StreamingResponse
    import asyncio

    async def log_generator():
        # First, yield all cached logs
        for log_line in list(dashboard_log_handler.recent_logs):
            yield f"data: {log_line}\n\n"

        # Create a thread-safe asyncio Queue to receive new logs
        q = asyncio.Queue()

        loop = asyncio.get_running_loop()

        class ListenerQueue:
            def put_nowait(self, item):
                loop.call_soon_threadsafe(q.put_nowait, item)

        listener = ListenerQueue()
        dashboard_log_handler.listeners.append(listener)

        try:
            while True:
                line = await q.get()
                yield f"data: {line}\n\n"
        except asyncio.CancelledError:
            pass
        finally:
            if listener in dashboard_log_handler.listeners:
                dashboard_log_handler.listeners.remove(listener)

    return StreamingResponse(log_generator(), media_type="text/event-stream")

@app.get("/api/dashboard/memories")
async def get_dashboard_memories(
    q: str | None = None,
    include_archived: bool = False,
    current_device: TokenData = Depends(verify_dashboard_auth),
    db: AsyncSession = Depends(get_db)
):
    """Retrieve and explore memories (with similarity search support)."""
    from friday_core.database import StructuredMemory

    if q:
        from chromadb.utils import embedding_functions
        default_ef = embedding_functions.DefaultEmbeddingFunction()
        query_vector = default_ef([q])[0]

        distance_col = StructuredMemory.embedding.cosine_distance(list(query_vector))
        stmt = (
            select(
                StructuredMemory.id,
                StructuredMemory.key,
                StructuredMemory.value,
                StructuredMemory.created_at,
                StructuredMemory.status,
                StructuredMemory.approved,
                distance_col.label("distance")
            )
        )
        if not include_archived:
            stmt = stmt.where(StructuredMemory.status != "archived")
        stmt = stmt.order_by(distance_col).limit(20)

        res = await db.execute(stmt)
        rows = res.all()

        results = []
        for r in rows:
            score = 1.0 - float(r.distance) if r.distance is not None else 1.0
            results.append({
                "id": str(r.id),
                "key": r.key,
                "value": r.value,
                "created_at": r.created_at.isoformat(),
                "score": round(score, 4),
                "status": r.status,
                "approved": r.approved
            })
        return results
    else:
        stmt = select(StructuredMemory)
        if not include_archived:
            stmt = stmt.where(StructuredMemory.status != "archived")
        stmt = stmt.order_by(StructuredMemory.created_at.desc()).limit(50)

        res = await db.execute(stmt)
        memories = res.scalars().all()
        return [{
            "id": str(m.id),
            "key": m.key,
            "value": m.value,
            "created_at": m.created_at.isoformat(),
            "score": 1.0,
            "status": m.status,
            "approved": m.approved
        } for m in memories]

@app.post("/api/dashboard/memories")
async def create_dashboard_memory(
    req: MemoryCreateRequest,
    current_device: TokenData = Depends(verify_dashboard_auth),
    db: AsyncSession = Depends(get_db)
):
    """Ingest a new memory directly, creating and saving its embedding."""
    from friday_core.database import StructuredMemory
    from chromadb.utils import embedding_functions

    default_ef = embedding_functions.DefaultEmbeddingFunction()
    emb_vector = default_ef([req.value])[0]

    new_mem = StructuredMemory(
        key=req.key,
        value=req.value,
        embedding=list(emb_vector),
        explicit=True,
        approved=True,
        status="active"
    )
    db.add(new_mem)
    await db.commit()
    return {"status": "success", "id": str(new_mem.id)}

@app.put("/api/dashboard/memories/{memory_id}")
async def update_dashboard_memory(
    memory_id: str,
    req: MemoryUpdateRequest,
    current_device: TokenData = Depends(verify_dashboard_auth),
    db: AsyncSession = Depends(get_db)
):
    """Update an existing semantic memory chunk key/value and recompute embedding if value changed."""
    from friday_core.database import StructuredMemory
    from chromadb.utils import embedding_functions

    try:
        mem_uuid = uuid.UUID(memory_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid memory ID UUID")

    stmt = select(StructuredMemory).where(StructuredMemory.id == mem_uuid)
    res = await db.execute(stmt)
    mem = res.scalar_one_or_none()

    if not mem:
        raise HTTPException(status_code=404, detail="Memory not found")

    # Re-calculate embedding if value is updated and different
    if mem.value != req.value:
        default_ef = embedding_functions.DefaultEmbeddingFunction()
        emb_vector = default_ef([req.value])[0]
        mem.value = req.value
        mem.embedding = list(emb_vector)

    mem.key = req.key
    if req.status is not None:
        mem.status = req.status
    if req.approved is not None:
        mem.approved = req.approved
    mem.updated_at = datetime.datetime.utcnow()

    await db.commit()
    return {"status": "success", "id": str(mem.id)}

@app.delete("/api/dashboard/memories/{memory_id}")
async def delete_dashboard_memory(
    memory_id: str,
    hard: bool = False,
    current_device: TokenData = Depends(verify_dashboard_auth),
    db: AsyncSession = Depends(get_db)
):
    """Forget/archive a semantic memory chunk (soft delete status='archived' by default)."""
    from friday_core.database import StructuredMemory

    try:
        mem_uuid = uuid.UUID(memory_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid memory ID UUID")

    stmt = select(StructuredMemory).where(StructuredMemory.id == mem_uuid)
    res = await db.execute(stmt)
    mem = res.scalar_one_or_none()

    if not mem:
        raise HTTPException(status_code=404, detail="Memory not found")

    if hard:
        await db.delete(mem)
    else:
        mem.status = "archived"
        mem.updated_at = datetime.datetime.utcnow()

    await db.commit()
    return {"status": "success"}

@app.get("/api/dashboard/memories/export")
async def export_dashboard_memories(
    current_device: TokenData = Depends(verify_dashboard_auth),
    db: AsyncSession = Depends(get_db)
):
    """Export all semantic and episodic memories as a downloadable JSON file."""
    from friday_core.database import StructuredMemory
    from fastapi.responses import JSONResponse

    stmt = select(StructuredMemory).order_by(StructuredMemory.created_at.desc())
    res = await db.execute(stmt)
    memories = res.scalars().all()

    export_data = []
    for m in memories:
        export_data.append({
            "id": str(m.id),
            "created_at": m.created_at.isoformat() if m.created_at else None,
            "updated_at": m.updated_at.isoformat() if m.updated_at else None,
            "key": m.key,
            "value": m.value,
            "explicit": m.explicit,
            "confidence": m.confidence,
            "approved": m.approved,
            "status": m.status,
            "source_turn_id": str(m.source_turn_id) if m.source_turn_id else None,
            "last_confirmed": m.last_confirmed.isoformat() if m.last_confirmed else None,
            "expires_at": m.expires_at.isoformat() if m.expires_at else None
        })

    return JSONResponse(
        content=export_data,
        headers={"Content-Disposition": "attachment; filename=friday_memories_export.json"}
    )

@app.post("/api/notifications/queue")
async def queue_notification(
    req: NotificationQueueRequest,
    current_device: TokenData = Depends(verify_dashboard_auth),
    db: AsyncSession = Depends(get_db)
):
    """Enqueue a notification for an offline or connected device."""
    from friday_core.database import QueuedNotification

    try:
        dev_uuid = uuid.UUID(req.device_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid device_id UUID")

    new_notif = QueuedNotification(
        device_id=dev_uuid,
        text=req.text
    )
    db.add(new_notif)
    await db.commit()
    return {"status": "success", "id": str(new_notif.id)}

@app.post("/api/notifications/{notification_id}/acknowledge")
async def acknowledge_notification(
    notification_id: str,
    current_device: TokenData = Depends(verify_dashboard_auth),
    db: AsyncSession = Depends(get_db)
):
    """Acknowledge receipt and delivery of a queued notification."""
    from friday_core.database import QueuedNotification

    try:
        notif_uuid = uuid.UUID(notification_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid notification ID UUID")

    stmt = select(QueuedNotification).where(QueuedNotification.id == notif_uuid)
    res = await db.execute(stmt)
    notif = res.scalar_one_or_none()

    if not notif:
        raise HTTPException(status_code=404, detail="Notification not found")

    notif.delivered = True
    notif.delivered_at = datetime.datetime.utcnow()
    await db.commit()
    return {"status": "success"}

@app.get("/api/dashboard/jobs")
async def get_dashboard_jobs(
    current_device: TokenData = Depends(verify_dashboard_auth),
    db: AsyncSession = Depends(get_db)
):
    """List historical background tasks in the database."""
    from friday_core.database import BackgroundJob

    stmt = select(BackgroundJob).order_by(BackgroundJob.created_at.desc()).limit(50)
    res = await db.execute(stmt)
    jobs = res.scalars().all()

    return [{
        "id": str(j.id),
        "name": j.name,
        "status": j.status,
        "payload": j.payload,
        "result": j.result[:500] if j.result else None,
        "created_at": j.created_at.isoformat() if j.created_at else None,
        "updated_at": j.updated_at.isoformat() if j.updated_at else None,
    } for j in jobs]

@app.post("/api/dashboard/jobs")
async def trigger_dashboard_job(
    req: JobCreateRequest,
    current_device: TokenData = Depends(verify_dashboard_auth),
    db: AsyncSession = Depends(get_db)
):
    """Enqueue curiosity learning tasks."""
    from friday_core.queue import enqueue_learn_job
    job_id = await enqueue_learn_job(req.topic)
    return {"status": "success", "job_id": str(job_id)}


@app.post("/api/dashboard/jobs/{id}/cancel")
async def cancel_dashboard_job(
    id: uuid.UUID,
    current_device: TokenData = Depends(verify_dashboard_auth),
    db: AsyncSession = Depends(get_db)
):
    """Mark a background job as cancelled."""
    stmt = select(BackgroundJob).where(BackgroundJob.id == id)
    res = await db.execute(stmt)
    job = res.scalar_one_or_none()
    if not job:
        raise HTTPException(status_code=404, detail="Background job not found")

    job.status = "failed"
    job.error = "Cancelled by user request"
    await db.commit()
    return {"status": "success"}


@app.post("/api/dashboard/jobs/{id}/pause")
async def pause_dashboard_job(
    id: uuid.UUID,
    current_device: TokenData = Depends(verify_dashboard_auth),
    db: AsyncSession = Depends(get_db)
):
    """Pause a background job."""
    stmt = select(BackgroundJob).where(BackgroundJob.id == id)
    res = await db.execute(stmt)
    job = res.scalar_one_or_none()
    if not job:
        raise HTTPException(status_code=404, detail="Background job not found")

    job.status = "paused"
    await db.commit()
    return {"status": "success"}


@app.post("/api/dashboard/jobs/{id}/resume")
async def resume_dashboard_job(
    id: uuid.UUID,
    current_device: TokenData = Depends(verify_dashboard_auth),
    db: AsyncSession = Depends(get_db)
):
    """Resume a paused background job."""
    stmt = select(BackgroundJob).where(BackgroundJob.id == id)
    res = await db.execute(stmt)
    job = res.scalar_one_or_none()
    if not job:
        raise HTTPException(status_code=404, detail="Background job not found")
    if job.status != "paused":
        raise HTTPException(status_code=400, detail=f"Job is in status '{job.status}' and cannot be resumed")

    job.status = "pending"
    await db.commit()

    # Enqueue back to arq redis
    from friday_core.queue import get_redis_pool
    pool = await get_redis_pool()
    try:
        if job.name == "learn_task":
            await pool.enqueue_job("learn_task", topic=job.payload.get("topic"), job_id=str(job.id))
        elif job.name == "routine_task":
            await pool.enqueue_job("routine_task", name=job.payload.get("routine"), job_id=str(job.id))
    finally:
        await pool.aclose()

    return {"status": "success"}


# ── NightOps Endpoints ──────────────────────────────────────────────────────

from friday_core.database import NightSession, Mission

class CreateNightSessionRequest(BaseModel):
    name: str
    allowed_workspaces: list[str]
    capabilities_contract: dict
    budgets: dict
    deadline: Optional[datetime.datetime] = None

class CreateMissionRequest(BaseModel):
    title: str
    type: str  # code, research, health_audit
    priority: int
    objective: str
    acceptance_criteria: list[str]
    git_config: Optional[dict] = None
    retry_budget: Optional[dict] = None

@app.post("/night/sessions")
async def create_night_session(req: CreateNightSessionRequest, db: AsyncSession = Depends(get_db)):
    session_id = uuid.uuid4()
    ns = NightSession(
        id=session_id,
        name=req.name,
        status="draft",
        allowed_workspaces=req.allowed_workspaces,
        capabilities_contract=req.capabilities_contract,
        budgets=req.budgets,
        deadline=req.deadline
    )
    db.add(ns)
    await db.commit()
    return {"status": "success", "session_id": str(session_id)}

@app.post("/night/sessions/{session_id}/missions")
async def create_night_mission(session_id: uuid.UUID, req: CreateMissionRequest, db: AsyncSession = Depends(get_db)):
    mission_id = uuid.uuid4()
    m = Mission(
        id=mission_id,
        session_id=session_id,
        title=req.title,
        type=req.type,
        status="ready",
        priority=req.priority,
        objective=req.objective,
        acceptance_criteria=req.acceptance_criteria,
        git_config=req.git_config or {},
        retry_budget=req.retry_budget or {}
    )
    db.add(m)
    await db.commit()
    return {"status": "success", "mission_id": str(mission_id)}

@app.post("/night/sessions/{session_id}/start")
async def start_night_session(session_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    stmt = update(NightSession).where(NightSession.id == session_id).values(status="running")
    res = await db.execute(stmt)
    if res.rowcount == 0:
        raise HTTPException(status_code=404, detail="Night session not found")
    await db.commit()

    # Marking the session 'running' is what makes its missions eligible; the
    # worker's nightops_tick cron picks them up within 30s. Nudge it now so
    # "start" feels immediate instead of waiting for the next tick.
    kicked = False
    try:
        from friday_core.queue import get_redis_pool
        pool = await get_redis_pool()
        try:
            await pool.enqueue_job("nightops_tick")
            kicked = True
        finally:
            await pool.aclose()
    except Exception as e:  # noqa: BLE001 — the cron still covers us
        print(f"[night] could not enqueue immediate tick ({e}); cron will pick it up")

    return {"status": "success", "kicked": kicked}

@app.post("/night/sessions/{session_id}/pause")
async def pause_night_session(session_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    stmt = update(NightSession).where(NightSession.id == session_id).values(status="paused")
    res = await db.execute(stmt)
    if res.rowcount == 0:
        raise HTTPException(status_code=404, detail="Night session not found")
    await db.commit()
    return {"status": "success"}

@app.post("/night/sessions/{session_id}/resume")
async def resume_night_session(session_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    stmt = update(NightSession).where(NightSession.id == session_id).values(status="running")
    res = await db.execute(stmt)
    if res.rowcount == 0:
        raise HTTPException(status_code=404, detail="Night session not found")
    await db.commit()
    return {"status": "success"}

@app.post("/night/sessions/{session_id}/cancel")
async def cancel_night_session(session_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    stmt = update(NightSession).where(NightSession.id == session_id).values(status="cancelled")
    res = await db.execute(stmt)
    if res.rowcount == 0:
        raise HTTPException(status_code=404, detail="Night session not found")
    await db.commit()
    return {"status": "success"}

@app.get("/night/sessions/{session_id}")
async def get_night_session(session_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    from sqlalchemy.orm import selectinload
    stmt = select(NightSession).where(NightSession.id == session_id).options(
        selectinload(NightSession.missions)
    )
    res = await db.execute(stmt)
    ns = res.scalars().first()
    if not ns:
        raise HTTPException(status_code=404, detail="Night session not found")
    return {
        "id": str(ns.id),
        "name": ns.name,
        "status": ns.status,
        "allowed_workspaces": ns.allowed_workspaces,
        "capabilities_contract": ns.capabilities_contract,
        "budgets": ns.budgets,
        "deadline": ns.deadline.isoformat() if ns.deadline else None,
        "missions": [
            {
                "id": str(m.id),
                "title": m.title,
                "type": m.type,
                "status": m.status,
                "priority": m.priority,
                "objective": m.objective
            }
            for m in ns.missions
        ]
    }

@app.get("/night/sessions/{session_id}/report")
async def get_night_session_report(session_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    from sqlalchemy.orm import selectinload
    stmt = select(NightSession).where(NightSession.id == session_id).options(
        selectinload(NightSession.missions).selectinload(Mission.steps)
    )
    res = await db.execute(stmt)
    ns = res.scalars().first()
    if not ns:
        raise HTTPException(status_code=404, detail="Night session not found")

    report = f"# NightOps Session Report: {ns.name}\n\n"
    report += f"Status: **{ns.status.upper()}**\n\n"
    report += "## Missions Summary\n\n"

    for m in ns.missions:
        report += f"### Mission: {m.title} ({m.status.upper()})\n"
        report += f"- Objective: {m.objective}\n"
        report += f"- Steps completed: {len([s for s in m.steps if s.status == 'completed'])}/{len(m.steps)}\n\n"

    return {"report_markdown": report}


# ── Voice Plane Endpoints ──────────────────────────────────────────────────




class VoiceTokenResponse(BaseModel):
    token: str
    room_name: str
    url: str
    conversation_id: uuid.UUID
    voice_session_id: uuid.UUID
    # Base64 32-byte E2EE frame-encryption key for this room, shared with
    # the mobile client over this same TLS+device-JWT-authenticated
    # response. The LiveKit worker fetches the
    # matching row by room_name when it joins.
    shared_key: str


class VoiceTokenRequest(BaseModel):
    conversation_id: uuid.UUID
    voice_session_id: uuid.UUID


async def get_current_device(
    credentials: HTTPAuthorizationCredentials = Depends(security_bearer)
) -> TokenData:
    """Dependency that extracts and validates the JWT Bearer access token from HTTP headers."""
    try:
        return verify_token(credentials.credentials, expected_type="access")
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid or expired access token: {e}"
        )


# ── Payload-bound biometric approval for R2/R3 actions ──────────────────────
# mobile/IMPLEMENTATION_TRACKER.md M4: "Add payload-bound BiometricPrompt
# approval for R2/R3 actions." Unlike /api/confirmations (a local-operator
# tap-to-approve, trusted only because it requires loopback/Tailscale
# network access), these endpoints are device-authenticated (JWT) AND
# require a signature from the phone's own Keystore private key over the
# EXACT (approval_id, tool_name, arguments) tuple — proof the phone's owner
# biometrically approved *this* action, not just tapped a network-adjacent
# button. PendingConfirmation rows from either execution path are materialized
# into device-bound ExecutionApproval rows when a phone polls.

class ApprovalInfo(BaseModel):
    id: uuid.UUID
    tool_name: str
    arguments: Optional[dict] = None
    risk_level: str
    status: str
    created_at: datetime.datetime
    expires_at: datetime.datetime
    payload_to_sign: str  # the exact string the device must sign to approve


class SignedApprovalRequest(BaseModel):
    signature: str  # base64 ECDSA signature over ApprovalInfo.payload_to_sign


def _approval_info(a: ExecutionApproval) -> ApprovalInfo:
    return ApprovalInfo(
        id=a.id,
        tool_name=a.tool_name,
        arguments=a.arguments,
        risk_level=a.risk_level,
        status=a.status,
        created_at=a.created_at,
        expires_at=a.expires_at,
        payload_to_sign=approval_payload_string(str(a.id), a.tool_name, a.arguments),
    )


async def _load_own_pending_approval(
    approval_id: uuid.UUID, current_device: TokenData, db: AsyncSession
) -> ExecutionApproval:
    stmt = select(ExecutionApproval).where(ExecutionApproval.id == approval_id)
    result = await db.execute(stmt)
    approval = result.scalar_one_or_none()
    if approval is None:
        raise HTTPException(status_code=404, detail="Approval request not found")
    if str(approval.device_id) != current_device.device_id:
        # Deliberately identical to "not found" — confirming an approval
        # exists for a DIFFERENT phone is itself information disclosure.
        raise HTTPException(status_code=404, detail="Approval request not found")
    if approval.status != "pending":
        raise HTTPException(status_code=400, detail=f"Approval is in status '{approval.status}'")
    if approval.expires_at < datetime.datetime.utcnow():
        approval.status = "expired"
        pending = await db.get(PendingConfirmation, approval.id)
        if pending is not None:
            pending.status = "expired"
        await db.commit()
        raise HTTPException(status_code=400, detail="Approval request has expired")
    return approval


def _approval_risk(tool_name: str) -> str:
    """Risk metadata for confirmations already known to be R2/R3."""
    return "R3" if tool_name in {"run_shell", "phone_uninstall"} else "R2"


async def _materialize_device_approvals(device_id: uuid.UUID, db: AsyncSession) -> None:
    """Expose real pending tool confirmations to exactly one paired phone.

    Both the legacy ToolRegistry and the kernel policy engine already create a
    PendingConfirmation before an R2/R3 action can run. Claim unassigned rows
    for the polling device and mirror them with the same UUID so either UI
    decision updates the one token the executor will later consume.
    """
    result = await db.execute(select(PendingConfirmation).where(
        PendingConfirmation.status == "pending",
        PendingConfirmation.expires_at > datetime.datetime.utcnow(),
        or_(PendingConfirmation.device_id.is_(None), PendingConfirmation.device_id == device_id),
    ))
    changed = False
    for pending in result.scalars().all():
        if pending.device_id is None:
            # Atomic claim: when two paired phones poll together, only one
            # update can still match device_id IS NULL.
            claim = await db.execute(
                update(PendingConfirmation)
                .where(PendingConfirmation.id == pending.id,
                       PendingConfirmation.device_id.is_(None))
                .values(device_id=device_id)
                .returning(PendingConfirmation.id)
            )
            if claim.scalar_one_or_none() is None:
                continue
            pending.device_id = device_id
            changed = True

        existing = await db.get(ExecutionApproval, pending.id)
        if existing is not None:
            if existing.device_id is None:
                existing.device_id = device_id
                changed = True
            continue
        db.add(ExecutionApproval(
            id=pending.id,
            device_id=device_id,
            tool_name=pending.tool_name,
            arguments=pending.args,
            risk_level=_approval_risk(pending.tool_name),
            status="pending",
            created_at=pending.created_at,
            expires_at=pending.expires_at,
        ))
        changed = True
    if changed:
        await db.commit()


@app.get("/device/approvals/pending", response_model=List[ApprovalInfo])
async def list_pending_approvals(
    current_device: TokenData = Depends(get_current_device),
    db: AsyncSession = Depends(get_db),
):
    """Return real R2/R3 actions awaiting this phone's biometric approval."""
    device_id = uuid.UUID(current_device.device_id)
    await _materialize_device_approvals(device_id, db)
    stmt = select(ExecutionApproval).where(
        ExecutionApproval.device_id == device_id,
        ExecutionApproval.status == "pending",
        ExecutionApproval.expires_at > datetime.datetime.utcnow(),
    ).order_by(ExecutionApproval.created_at.desc())
    result = await db.execute(stmt)
    return [_approval_info(a) for a in result.scalars().all()]


@app.post("/device/approvals/{approval_id}/approve")
async def approve_signed(
    approval_id: uuid.UUID,
    req: SignedApprovalRequest,
    current_device: TokenData = Depends(get_current_device),
    db: AsyncSession = Depends(get_db),
):
    approval = await _load_own_pending_approval(approval_id, current_device, db)

    stmt = select(Device).where(Device.id == approval.device_id)
    result = await db.execute(stmt)
    device = result.scalar_one_or_none()
    if device is None or not device.public_key:
        raise HTTPException(status_code=400, detail="Device has no signing key on file")

    valid = verify_approval_signature(
        device.public_key, str(approval.id), approval.tool_name, approval.arguments, req.signature,
    )
    if not valid:
        raise HTTPException(status_code=401, detail="Signature does not match this approval")

    approval.status = "approved"
    approval.decided_at = datetime.datetime.utcnow()
    approval.decision_source = "phone_biometric"
    pending = await db.get(PendingConfirmation, approval.id)
    if pending is not None:
        pending.status = "approved"
    await db.commit()
    return {"status": "approved"}


@app.post("/device/approvals/{approval_id}/reject")
async def reject_signed(
    approval_id: uuid.UUID,
    current_device: TokenData = Depends(get_current_device),
    db: AsyncSession = Depends(get_db),
):
    # A rejection doesn't grant any capability, so it doesn't need a
    # signature — the device-authenticated JWT alone is enough to prevent
    # some other party from silently blocking the phone owner's action.
    approval = await _load_own_pending_approval(approval_id, current_device, db)
    approval.status = "rejected"
    approval.decided_at = datetime.datetime.utcnow()
    approval.decision_source = "phone_biometric"
    pending = await db.get(PendingConfirmation, approval.id)
    if pending is not None:
        pending.status = "rejected"
    await db.commit()
    return {"status": "rejected"}


@app.post("/voice/token", response_model=VoiceTokenResponse)
async def get_voice_token(
    req: VoiceTokenRequest,
    current_device: TokenData = Depends(get_current_device),
    db: AsyncSession = Depends(get_db),
):
    """Generates a short-lived, cryptographically signed LiveKit connection token for authenticated devices."""
    from livekit import api
    from friday_core.security import is_weak_secret

    if "voice" not in current_device.scopes:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Device token is missing the voice scope.",
        )

    if is_weak_secret(settings.livekit.api_secret) or len(settings.livekit.api_secret) < 32:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="LiveKit API secret is not configured securely.",
        )
    livekit_url = settings.livekit.url.strip()
    if livekit_url.startswith("https://"):
        livekit_url = "wss://" + livekit_url.removeprefix("https://")
    if not livekit_url.startswith("wss://"):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Mobile LiveKit endpoint must use wss://.",
        )

    device_uuid = uuid.UUID(current_device.device_id)
    result = await db.execute(select(Device).where(
        Device.id == device_uuid,
        Device.is_active == True,
    ))
    if result.scalar_one_or_none() is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Device is revoked or inactive.")

    from friday_core.database import Conversation
    conversation_result = await db.execute(
        select(Conversation).where(Conversation.id == req.conversation_id)
    )
    if conversation_result.scalar_one_or_none() is None:
        db.add(Conversation(id=req.conversation_id))
        await db.flush()

    room = f"baymax-{req.voice_session_id.hex}"
    identity = str(current_device.device_id)
    # Human-readable label for room logs
    name = f"device_{identity[:8]}"

    # E2EE (P0 #10): one random 32-byte key per room, valid for the same
    # 10-minute TTL as the token. The LiveKit SFU (self-hosted or not)
    # relays only encrypted frames and never sees this key.
    import base64
    shared_key_b64 = base64.b64encode(secrets.token_bytes(32)).decode("ascii")
    await db.execute(
        pg_insert(LiveKitRoomKey)
        .values(
            room_name=room,
            key_b64=shared_key_b64,
            expires_at=datetime.datetime.utcnow() + datetime.timedelta(minutes=10),
        )
        .on_conflict_do_update(
            index_elements=[LiveKitRoomKey.room_name],
            set_={"key_b64": shared_key_b64, "expires_at": datetime.datetime.utcnow() + datetime.timedelta(minutes=10)},
        )
    )
    await db.commit()

    try:
        token = api.AccessToken(
            settings.livekit.api_key,
            settings.livekit.api_secret
        )
        token.with_identity(identity)
        token.with_name(name)
        token.with_metadata(json.dumps({
            "device_id": identity,
            "conversation_id": str(req.conversation_id),
            "voice_session_id": str(req.voice_session_id),
        }))
        token.with_ttl(datetime.timedelta(minutes=10))
        token.with_grants(api.VideoGrants(
            room_join=True,
            room=room,
            can_publish=True,
            can_subscribe=True,
            can_publish_data=False,
            can_publish_sources=["microphone"],
        ))

        jwt_token = token.to_jwt()

        return VoiceTokenResponse(
            token=jwt_token,
            room_name=room,
            url=livekit_url,
            conversation_id=req.conversation_id,
            voice_session_id=req.voice_session_id,
            shared_key=shared_key_b64,
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate LiveKit connection token: {e}"
        )


class ProcessTurnRequest(BaseModel):
    text: str
    source: str = "pc"
    speak: bool = False
    extra_system: Optional[str] = None
    num_predict: Optional[int] = None
    conversation_id: Optional[uuid.UUID] = None


async def require_internal_runtime(request: Request) -> None:
    """Keep raw Runtime execution behind loopback or a strong service token."""
    client_host = request.client.host if request.client else None
    try:
        if client_host and ipaddress.ip_address(client_host).is_loopback:
            return
    except ValueError:
        pass

    expected = os.getenv("FRIDAY_RUNTIME_SERVICE_TOKEN", "")
    supplied = request.headers.get("authorization", "")
    if supplied.lower().startswith("bearer "):
        supplied = supplied[7:].strip()
    else:
        supplied = ""

    from friday_core.security import is_weak_secret
    if (
        is_weak_secret(expected)
        or len(expected) < 32
        or not supplied
        or not secrets.compare_digest(supplied, expected)
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Internal Runtime authentication required.",
        )


def _serialize_turn_output(turn_output):
    return {
        "display_text": turn_output.display_text,
        "speech_text": turn_output.speech_text,
        # §18's third field (P1.3.4): whether the client should keep the
        # microphone open for a follow-up. A client that has to guess this
        # from the wording of the reply guesses wrong.
        "continue_listening": getattr(turn_output, "continue_listening", True),
        "generation_id": turn_output.generation_id,
        "thinking": turn_output.thinking,
        "tool_events": [
            {"name": ev.name, "args": ev.args, "result": ev.result, "risk_level": ev.risk_level}
            for ev in turn_output.tool_events
        ],
    }


@app.post("/api/v1/process_turn")
async def api_process_turn(
    req: ProcessTurnRequest,
    _internal: None = Depends(require_internal_runtime),
):
    global orchestrator
    if orchestrator is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Friday orchestrator not active"
        )

    loop = asyncio.get_running_loop()
    turn_output = await loop.run_in_executor(
        None,
        lambda: orchestrator.process_turn(
            req.text,
            source=req.source,
            speak=req.speak,
            extra_system=req.extra_system,
            num_predict=req.num_predict,
            conversation_id=req.conversation_id,
        )
    )

    return _serialize_turn_output(turn_output)


@app.post("/api/v1/process_turn/stream")
async def api_process_turn_stream(
    req: ProcessTurnRequest,
    _internal: None = Depends(require_internal_runtime),
):
    """Stream sentence boundaries and one final authoritative turn as NDJSON."""
    from fastapi.responses import StreamingResponse

    if orchestrator is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Friday orchestrator not active",
        )

    async def generate():
        loop = asyncio.get_running_loop()
        events: asyncio.Queue = asyncio.Queue()

        def on_sentence(sentence: str) -> None:
            loop.call_soon_threadsafe(
                events.put_nowait,
                {"type": "sentence", "text": sentence},
            )

        async def execute_turn() -> None:
            try:
                turn_output = await loop.run_in_executor(
                    None,
                    lambda: orchestrator.process_turn(
                        req.text,
                        source=req.source,
                        on_sentence=on_sentence,
                        speak=req.speak,
                        extra_system=req.extra_system,
                        num_predict=req.num_predict,
                        conversation_id=req.conversation_id,
                    ),
                )
                await events.put({
                    "type": "final",
                    "turn": _serialize_turn_output(turn_output),
                })
            except Exception as exc:  # noqa: BLE001
                await events.put({
                    "type": "error",
                    "reason": f"{type(exc).__name__}: {exc}",
                })

        worker = asyncio.create_task(execute_turn())
        try:
            while True:
                event = await events.get()
                yield json.dumps(event, separators=(",", ":")) + "\n"
                if event["type"] in ("final", "error"):
                    break
        finally:
            await worker

    return StreamingResponse(generate(), media_type="application/x-ndjson")


# ── WebSocket Server Endpoint ──────────────────────────────────────────────

from fastapi import WebSocket, WebSocketDisconnect
from friday_core.event_bus import event_bus


def _authenticate_ws_token(token: str, client_host: Optional[str]):
    """Resolve a WebSocket credential to a TokenData, or None if it is invalid.

    Two credential types are accepted:

    1. A device JWT issued by /device/auth — works from anywhere the transport
       layer allows (loopback or Tailscale).
    2. The local control token (PHONE_HUB_TOKEN) — accepted ONLY from loopback,
       and only when it is not one of the well-known shipped defaults. This is
       what the on-machine HUD uses; it is deliberately not usable over the
       network, where a real paired device identity is required instead.
    """
    from friday_core.security import TokenData, is_weak_secret

    local_token = settings.phone.token or ""
    if local_token and secrets.compare_digest(token, local_token):
        if is_weak_secret(local_token):
            print("[ws] auth rejected: PHONE_HUB_TOKEN is still a shipped default — "
                  "run ./scripts/rotate-secrets.sh")
            return None
        is_loopback = False
        try:
            is_loopback = client_host is not None and ipaddress.ip_address(client_host).is_loopback
        except ValueError:
            is_loopback = False
        if not is_loopback:
            print("[ws] auth rejected: local control token used from a non-loopback address")
            return None
        # Local HUD: no device identity, and no voice scope.
        return TokenData(
            device_id="00000000-0000-0000-0000-000000000000",
            scopes=["chat"],
        )

    try:
        return verify_token(token)
    except Exception as e:
        print(f"[ws] auth rejected: token verification failed ({type(e).__name__})")
        return None


@app.websocket("/ws")
async def websocket_endpoint(
    websocket: WebSocket,
    last_seen_event_id: Optional[int] = None,
    conversation_id: Optional[uuid.UUID] = None,
):
    client_host = websocket.client.host if websocket.client else None

    # Enforce Tailscale-only for WebSockets
    if not settings.allow_non_tailscale:
        if not client_host:
            # Abort handshake
            return
        try:
            client_ip = ipaddress.ip_address(client_host)
            tailscale_net = ipaddress.ip_network("100.64.0.0/10")
            if not (client_ip.is_loopback or client_ip in tailscale_net):
                # Abort handshake
                return
        except ValueError:
            return

    # Accept the connection
    await websocket.accept()

    # 1. Authenticate connection.
    #
    # Credentials are NEVER read from the query string: the URL ends up in
    # uvicorn's access log (which this process tees into observer/*.log) and in
    # any proxy in between. Two accepted transports:
    #   A. Subprotocol header: "friday-auth-<TOKEN>"
    #   B. First message within 3s: {"type": "auth", "token": "..."}
    token = None

    protocols = websocket.headers.get("sec-websocket-protocol", "").split(",")
    for p in protocols:
        p = p.strip()
        if p.startswith("friday-auth-"):
            token = p[len("friday-auth-"):]
            break

    if not token:
        # Wait for the first message to authenticate
        try:
            auth_msg = await asyncio.wait_for(websocket.receive_json(), timeout=3.0)
            if auth_msg.get("type") == "auth" and auth_msg.get("token"):
                token = auth_msg["token"]
            else:
                print("[ws] auth rejected: first message was not an auth payload")
                await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Authentication required")
                return
        except Exception as e:
            print(f"[ws] auth rejected: {type(e).__name__}")
            await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Authentication timeout")
            return

    if websocket.query_params.get("token"):
        # Refuse rather than silently accept — otherwise a client "works" while
        # leaking its credential into every log line.
        print("[ws] auth rejected: token supplied in query string")
        await websocket.close(
            code=status.WS_1008_POLICY_VIOLATION,
            reason="Send the token via the friday-auth- subprotocol, not the URL",
        )
        return

    token_data = _authenticate_ws_token(token, client_host)
    if token_data is None:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Invalid token")
        return

    # Authorized! Device ID is stored in token_data.device_id
    device_uuid = uuid.UUID(token_data.device_id)

    from friday_core.database import async_session_maker, QueuedNotification
    # Populated below for devices using the asymmetric identity (M0) — used
    # to require and verify a signed envelope on messages that trigger real
    # actions (P0 #9). None for legacy shared-device_key devices, which have
    # no Keystore keypair to sign with; those are unaffected, matching how
    # the rest of the asymmetric-identity rollout treats legacy devices.
    device_public_key: Optional[str] = None

    async with async_session_maker() as db:
        if str(device_uuid) != "00000000-0000-0000-0000-000000000000":
            active_result = await db.execute(select(Device).where(
                Device.id == device_uuid,
                Device.is_active == True,
            ))
            active_device = active_result.scalar_one_or_none()
            if active_device is None:
                await websocket.close(
                    code=status.WS_1008_POLICY_VIOLATION,
                    reason="Device is revoked or inactive",
                )
                return
            device_public_key = active_device.public_key

        if phone_hub is not None:
            phone_hub.register(str(device_uuid), websocket)
            if str(device_uuid) != _LOCAL_HUD_DEVICE_ID:
                # A real phone joined — tell every connected client
                # (desktop HUD included) so its "mobile connected" signal
                # updates immediately, not just on its own next reconnect.
                phone_hub.send_to_all(_mobile_device_status())

        # 1.5. Deliver queued notifications
        stmt_notif = (
            select(QueuedNotification)
            .where(QueuedNotification.device_id == device_uuid)
            .where(QueuedNotification.delivered == False)
        )
        res_notif = await db.execute(stmt_notif)
        pending_notifs = res_notif.scalars().all()
        for notif in pending_notifs:
            await websocket.send_json({
                "type": "notify",
                "id": str(notif.id),
                "text": notif.text
            })

        # 2. Replay missed events if requested (via query param or custom query)
        if last_seen_event_id is not None:
            missed_events = await event_bus.get_events_since(
                last_seen_event_id,
                db,
                device_id=device_uuid,
                conversation_id=conversation_id,
            )
            for evt in missed_events:
                await websocket.send_json(evt)

        # These two reads each implicitly opened a transaction that would
        # otherwise stay "idle in transaction" for as long as this WebSocket
        # stays connected — for the desktop HUD's own loopback connection
        # that's effectively the process lifetime, which was observed live
        # blocking schema-altering queries (e.g. ALTER TABLE) for 10+ minutes
        # at a time. Nothing here was a write, so commit is a no-op besides
        # releasing the transaction/locks.
        await db.commit()

        # Send ready and current operating mode signals to transition frontend out of loading
        current_mode = "LOCAL"
        if orchestrator is not None and orchestrator.kernel is not None:
            current_mode = orchestrator.kernel.modes.get_mode().value

        await websocket.send_json({
            "type": "operating_mode",
            "value": current_mode
        })
        await websocket.send_json(_mobile_device_status())
        await websocket.send_json({
            "type": "ready"
        })

        # 3. Subscribe to Redis Pub-Sub channel
        pubsub = await event_bus.subscribe()

        active_conversation_id = conversation_id

        async def read_from_redis():
            try:
                while True:
                    msg = await pubsub.get_message(ignore_subscribe_messages=True, timeout=1.0)
                    if msg and msg.get("type") == "message":
                        try:
                            evt_data = json.loads(msg["data"])
                            evt_device_id = evt_data.get("device_id")
                            evt_conversation_id = evt_data.get("conversation_id")
                            is_local_dummy = str(device_uuid) == "00000000-0000-0000-0000-000000000000"
                            is_device_event = evt_device_id == str(device_uuid)
                            is_system_global = evt_device_id is None and evt_conversation_id is None
                            is_active_conversation = (
                                evt_device_id is None
                                and active_conversation_id is not None
                                and evt_conversation_id == str(active_conversation_id)
                            )
                            # Never treat another device's targeted event as a
                            # global broadcast. Conversation-global events are
                            # visible only after this client selects that ID.
                            if is_local_dummy or is_device_event or is_system_global or is_active_conversation:
                                # Translate/Map to backward-compatible format for legacy clients
                                event_type = evt_data.get("event_type")
                                payload = evt_data.get("payload", {})
                                if event_type == "user_turn_committed":
                                    legacy_msg = {"type": "heard", "text": payload.get("text", "")}
                                    await websocket.send_json(legacy_msg)
                                elif event_type == "agent_final":
                                    legacy_msg = {
                                        "type": "reply",
                                        "text": payload.get("display_text", ""),
                                        "speak": False,
                                    }
                                    # Hand the trace back so the client can quote
                                    # it on its next envelope and the whole
                                    # conversation stays one causal chain.
                                    if payload.get("trace"):
                                        legacy_msg["trace"] = payload["trace"]
                                    await websocket.send_json(legacy_msg)
                                elif event_type == "agent_thinking":
                                    legacy_msg = {"type": "state", "value": "thinking"}
                                    await websocket.send_json(legacy_msg)
                                elif event_type == "listening":
                                    legacy_msg = {"type": "state", "value": "listening"}
                                    await websocket.send_json(legacy_msg)
                                else:
                                    # Forward original raw event
                                    await websocket.send_text(msg["data"])
                        except Exception as e:
                            import traceback
                            print(f"[ws] Inner subscriber error: {e}")
                            traceback.print_exc()
                            # Fallback: if message is not json or doesn't have device_id, send it
                            await websocket.send_text(msg["data"])
            except asyncio.CancelledError:
                pass
            except Exception as e:
                import traceback
                print(f"[ws] Error in read_from_redis: {e}")
                traceback.print_exc()

        # Start the background task to pipe Redis messages to the client
        redis_task = asyncio.create_task(read_from_redis())

        try:
            # Loop for receiving messages/commands from the client
            while True:
                client_msg = await websocket.receive_json()

                msg_type = client_msg.get("type") or client_msg.get("cmd")
                if msg_type == "acknowledge":
                    notif_id = client_msg.get("id")
                    if notif_id:
                        try:
                            notif_uuid = uuid.UUID(notif_id)
                            notif_stmt = select(QueuedNotification).where(QueuedNotification.id == notif_uuid)
                            notif_res = await db.execute(notif_stmt)
                            notif_obj = notif_res.scalar_one_or_none()
                            if notif_obj:
                                notif_obj.delivered = True
                                notif_obj.delivered_at = datetime.datetime.utcnow()
                                await db.commit()
                        except ValueError:
                            pass
                # Example message routing: Client requests catch-up mid-session
                elif msg_type == "catch_up":
                    last_id = client_msg.get("last_seen_id")
                    raw_catchup_conversation = client_msg.get("conversation_id")
                    if raw_catchup_conversation:
                        try:
                            active_conversation_id = uuid.UUID(str(raw_catchup_conversation))
                        except ValueError:
                            await websocket.send_json({
                                "type": "catch_up.failed",
                                "reason": "invalid conversation_id",
                            })
                            continue
                    if last_id is not None:
                        missed = await event_bus.get_events_since(
                            last_id,
                            db,
                            device_id=device_uuid,
                            conversation_id=active_conversation_id,
                        )
                        for evt in missed:
                            await websocket.send_json(evt)
                elif msg_type == "event_ack":
                    # The APK persists its replay cursor locally. Touch the
                    # authenticated device record so operators can distinguish
                    # active/replaying devices from stale credentials without
                    # trusting a client-supplied device ID.
                    stmt_device = select(Device).where(Device.id == device_uuid)
                    result_device = await db.execute(stmt_device)
                    device = result_device.scalar_one_or_none()
                    if device is not None:
                        device.last_seen = datetime.datetime.utcnow()
                        await db.commit()
                # Other text events / actions triggered from paired clients
                elif msg_type in ("text_command", "chat", "text"):
                    # Save the Turn / Event
                    text_content = client_msg.get("text", "")
                    turn_id = client_msg.get("turn_id")

                    if "chat" not in token_data.scopes:
                        await websocket.send_json({
                            "type": "turn.failed",
                            "turn_id": turn_id,
                            "reason": "device token is missing the chat scope",
                        })
                        continue

                    # Signed envelopes (P0 #9): a device using the
                    # asymmetric identity (has a public_key on file) must
                    # sign every chat/text_command envelope with its
                    # Keystore private key. This means a bearer access
                    # token alone — e.g. one lifted from logs or process
                    # memory — is not sufficient to make BAYMAX act; the
                    # attacker would also need the non-exportable private
                    # key. Legacy shared-device_key devices have no
                    # Keystore keypair to sign with and are unaffected.
                    if device_public_key:
                        sig = client_msg.get("sig")
                        valid_sig = bool(sig) and verify_envelope_signature(
                            device_public_key, msg_type, turn_id,
                            client_msg.get("sequence"), text_content, sig,
                        )
                        if not valid_sig:
                            await websocket.send_json({
                                "type": "turn.failed",
                                "turn_id": turn_id,
                                "reason": "missing or invalid envelope signature",
                            })
                            continue

                    # Idempotency: the same turn_id delivered twice (e.g. a
                    # client-side retry after a dropped ack) must not
                    # re-invoke the orchestrator a second time — that would
                    # re-run any tool calls the turn made. Replay the stored
                    # terminal result instead.
                    if turn_id:
                        existing_turn = await db.get(ProcessedTurn, turn_id)
                        if existing_turn is not None:
                            await websocket.send_json({
                                "type": "reply",
                                "text": existing_turn.display_text,
                                "speak": False,
                                "turn_id": turn_id,
                            })
                            continue

                    conversation_uuid = None
                    raw_conversation_id = client_msg.get("conversation_id")
                    if raw_conversation_id:
                        try:
                            conversation_uuid = uuid.UUID(str(raw_conversation_id))
                        except ValueError:
                            await websocket.send_json({
                                "type": "turn.failed",
                                "turn_id": turn_id,
                                "reason": "invalid conversation_id",
                            })
                            continue

                        active_conversation_id = conversation_uuid

                        from friday_core.database import Conversation
                        conversation_result = await db.execute(
                            select(Conversation).where(Conversation.id == conversation_uuid)
                        )
                        if conversation_result.scalar_one_or_none() is None:
                            db.add(Conversation(id=conversation_uuid))
                            await db.flush()

                    # If device is using the legacy dummy token, do not pass device_id to avoid FK constraint failures
                    pub_device_id = None if str(device_uuid) == "00000000-0000-0000-0000-000000000000" else device_uuid

                    # Broadcast turn committed
                    await event_bus.publish(
                        event_type="user_turn_committed",
                        payload={
                            "text": text_content,
                            "turn_id": turn_id,
                            "voice_session_id": client_msg.get("voice_session_id"),
                            "sequence": client_msg.get("sequence"),
                        },
                        db=db,
                        device_id=pub_device_id,
                        conversation_id=conversation_uuid,
                    )
                    await db.commit()

                    # Process turn via orchestrator in executor to keep WS responsive
                    if orchestrator is not None:
                        loop = asyncio.get_running_loop()

                        # P0.1.2: adopt the client's trace if it sent one, so a
                        # turn started on the phone and served here is ONE causal
                        # chain rather than two unrelated halves. If the client
                        # sent nothing, a trace is minted and returned below so
                        # it can quote it back on the next envelope.
                        from friday_core.observability import (
                            TraceContext, adopt, current, new_trace)

                        incoming = TraceContext.from_dict(client_msg.get("trace"))
                        turn_trace = (incoming or new_trace()).child(
                            turn_id=str(turn_id) if turn_id else None,
                            device_id=str(getattr(token_data, "device_id", "") or "") or None,
                            conversation_id=(str(conversation_uuid)
                                             if conversation_uuid else None),
                        )

                        def _run_turn(ctx=turn_trace):
                            # run_in_executor uses a worker THREAD, which does
                            # not inherit contextvars — the trace has to be
                            # adopted on the far side or every span from this
                            # turn lands on no trace at all.
                            from friday_core.observability.spans import span as _span

                            with adopt(ctx):
                                # The same span name the voice loop uses. It is
                                # one user turn either way, and every consumer
                                # (viewer, doctor, regression detection) keys
                                # off this name — a second name would mean
                                # teaching all of them set membership for no
                                # semantic gain. `channel` carries the
                                # distinction instead.
                                with _span("voice.turn", component="api",
                                           channel=("voice" if client_msg.get("voice")
                                                    else "text")) as turn_span:
                                    result = orchestrator.process_turn(
                                        text_content,
                                        source=("phone_voice" if client_msg.get("voice")
                                                else "phone"),
                                        speak=bool(client_msg.get("voice")),
                                        conversation_id=conversation_uuid,
                                    )
                                    spoke = bool(getattr(result, "speech_text", ""))
                                    turn_span.set(
                                        outcome="answered" if spoke else "nothing_to_say",
                                        # A text turn owes the user words on a
                                        # screen, not audio, so INV-002 must not
                                        # read it as a silent failure.
                                        had_speech_text=False,
                                        audio_delivered=False,
                                    )
                                    return result

                        turn_output = await loop.run_in_executor(None, _run_turn)

                        # Broadcast final agent reply event to all listening clients
                        await event_bus.publish(
                            event_type="agent_final",
                            payload={
                                "display_text": turn_output.display_text,
                                "speech_text": turn_output.speech_text,
                                "continue_listening": getattr(
                                    turn_output, "continue_listening", True),
                                "generation_id": turn_output.generation_id,
                                "thinking": turn_output.thinking,
                                "turn_id": turn_id,
                                "voice_session_id": client_msg.get("voice_session_id"),
                                # So a listener correlating this event with the
                                # turn that produced it has the causal chain,
                                # not just the text.
                                "trace": turn_trace.to_dict(),
                            },
                            db=db,
                            device_id=pub_device_id,
                            conversation_id=conversation_uuid,
                        )
                        if turn_id:
                            db.add(ProcessedTurn(
                                turn_id=turn_id,
                                conversation_id=conversation_uuid,
                                display_text=turn_output.display_text,
                                speech_text=turn_output.speech_text,
                                generation_id=turn_output.generation_id,
                            ))
                        await db.commit()
                else:
                    if phone_hub is not None:
                        phone_hub.handle_message(str(device_uuid), client_msg)
        except WebSocketDisconnect:
            pass
        except Exception as e:
            import traceback
            print(f"[ws] Error in websocket endpoint: {e}")
            traceback.print_exc()
        finally:
            # Cleanup
            redis_task.cancel()
            try:
                await redis_task
            except asyncio.CancelledError:
                pass
            with suppress(Exception):
                await pubsub.unsubscribe()
            with suppress(Exception):
                await pubsub.aclose()
            if phone_hub is not None:
                phone_hub.unregister(str(device_uuid))
                if str(device_uuid) != _LOCAL_HUD_DEVICE_ID:
                    phone_hub.send_to_all(_mobile_device_status())
