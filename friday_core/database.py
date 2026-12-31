"""Database models and session helpers using SQLAlchemy and PostgreSQL + pgvector."""
from __future__ import annotations

import asyncio
import datetime
import threading
import uuid
from typing import AsyncGenerator

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    BigInteger,
    JSON,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import ARRAY, UUID as PG_UUID
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import declarative_base, relationship

from friday_core.config import settings

# Loop-specific engine registry to prevent asyncio event loop conflicts
_engines = {}
_session_makers = {}
_db_lock = threading.RLock()


def get_engine():
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    loop_id = id(loop) if loop is not None else 0
    with _db_lock:
        if loop_id not in _engines:
            _engines[loop_id] = create_async_engine(
                settings.db.async_url,
                pool_pre_ping=True,
                future=True,
            )
        return _engines[loop_id]


def get_session_maker():
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    loop_id = id(loop) if loop is not None else 0
    with _db_lock:
        if loop_id not in _session_makers:
            _session_makers[loop_id] = async_sessionmaker(
                get_engine(),
                class_=AsyncSession,
                expire_on_commit=False,
            )
        return _session_makers[loop_id]


class AsyncSessionMakerProxy:
    """Proxy class that delegates calls to the loop-scoped async_sessionmaker instance."""
    def __call__(self, *args, **kwargs):
        maker = get_session_maker()
        return maker(*args, **kwargs)


async_session_maker = AsyncSessionMakerProxy()

Base = declarative_base()
class AsyncLoopThread:
    """Manages a single background thread with a running asyncio event loop.
    Ensures database connection context is pinned to a single loop.
    """
    def __init__(self):
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def run(self, coro):
        future = asyncio.run_coroutine_threadsafe(coro, self.loop)
        return future.result()


_sync_runner = None
_runner_lock = threading.Lock()

def run_db_sync(coro):
    """Executes async database coroutines synchronously on a dedicated event loop thread."""
    global _sync_runner
    if _sync_runner is None:
        with _runner_lock:
            if _sync_runner is None:
                _sync_runner = AsyncLoopThread()
    return _sync_runner.run(coro)



# Dependency to get db session in FastAPI
async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with async_session_maker() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


# ── ORM Models ─────────────────────────────────────────────────────────────

class Device(Base):
    """Registered devices (phones, laptops, QML HUDs, etc.)."""
    __tablename__ = "devices"

    id = Column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name = Column(String(255), nullable=False)
    # Legacy shared-secret path (mobile/IMPLEMENTATION_TRACKER.md M0: being
    # replaced). A hash of a server-generated secret the client had to store
    # and present on every auth — a leak of this value (backup extraction,
    # MITM'd pairing, server breach) lets an attacker impersonate the device
    # indefinitely. Nullable now: new pairings use public_key instead: the
    # client generates a non-exportable Keystore keypair, sends only the
    # public half, and proves possession per auth by signing a fresh
    # single-use challenge — nothing secret ever crosses the wire or sits in
    # this table. Devices with a device_key and no public_key are still
    # legacy-authenticated until they re-pair.
    device_key = Column(String(512), nullable=True)
    public_key = Column(Text, nullable=True)  # PEM-encoded EC (P-256) public key
    scopes = Column(ARRAY(String), nullable=False, default=list)
    paired_at = Column(DateTime, default=datetime.datetime.utcnow)
    last_seen = Column(DateTime, default=datetime.datetime.utcnow)
    is_active = Column(Boolean, default=True)

    # Relationships
    refresh_tokens = relationship("RefreshToken", back_populates="device", cascade="all, delete-orphan")
    challenges = relationship("DeviceChallenge", back_populates="device", cascade="all, delete-orphan")


class RefreshToken(Base):
    """Revocable device-bound refresh tokens."""
    __tablename__ = "refresh_tokens"

    token = Column(String(512), primary_key=True)
    device_id = Column(PG_UUID(as_uuid=True), ForeignKey("devices.id", ondelete="CASCADE"), nullable=False)
    expires_at = Column(DateTime, nullable=False)
    revoked = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    device = relationship("Device", back_populates="refresh_tokens")


class DeviceChallenge(Base):
    """A single-use, expiring nonce issued to a device with a public_key, so
    it can prove possession of the matching private key by signing it —
    the asymmetric replacement for presenting a shared device_key secret."""
    __tablename__ = "device_challenges"

    id = Column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    device_id = Column(PG_UUID(as_uuid=True), ForeignKey("devices.id", ondelete="CASCADE"), nullable=False)
    nonce = Column(String(128), nullable=False)  # base64, the exact bytes the client must sign
    expires_at = Column(DateTime, nullable=False)
    used = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    device = relationship("Device", back_populates="challenges")


class PairingCode(Base):
    """Temporary pairing codes shown on local screen to authenticate new devices."""
    __tablename__ = "pairing_codes"

    code = Column(String(16), primary_key=True)
    device_id = Column(PG_UUID(as_uuid=True), nullable=False, default=uuid.uuid4)
    device_name = Column(String(255), nullable=False)
    scopes = Column(ARRAY(String), nullable=False, default=list)
    expires_at = Column(DateTime, nullable=False)
    is_used = Column(Boolean, default=False)


class LiveKitRoomKey(Base):
    """Per-room E2EE shared key for LiveKit media (MOBILE-APP-ISSUE.MD P0
    #10 "Add E2EE to LiveKit media"). Generated once at `/voice/token` mint
    time and consumed once by the LiveKit worker when it joins the same
    room — LiveKit rooms here are single-session (10-minute TTL, one room
    per voice session) so there's no rotation or multi-session reuse to
    design for. The key itself never touches the LiveKit SFU; both
    endpoints derive frame encryption from it locally."""
    __tablename__ = "livekit_room_keys"

    room_name = Column(String(255), primary_key=True)
    key_b64 = Column(String(64), nullable=False)  # 32 random bytes, base64
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    expires_at = Column(DateTime, nullable=False)


class ProcessedTurn(Base):
    """Idempotency record for a client-generated WS `turn_id`
    (mobile/IMPLEMENTATION_TRACKER.md M2 "exactly-one terminal delivery
    state"). If the exact same turn_id is ever delivered twice — e.g. a
    client-side retry after a dropped ack — the orchestrator must not run
    a second time (that would re-execute any tool calls the turn made);
    the stored terminal result is replayed instead."""
    __tablename__ = "processed_turns"

    turn_id = Column(String(128), primary_key=True)
    conversation_id = Column(PG_UUID(as_uuid=True), nullable=True)
    display_text = Column(Text, nullable=True)
    speech_text = Column(Text, nullable=True)
    generation_id = Column(String(128), nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)


class Conversation(Base):
    """Friday's conversations/sessions."""
    __tablename__ = "conversations"

    id = Column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    title = Column(String(255), nullable=True)

    turns = relationship("Turn", back_populates="conversation", order_by="Turn.timestamp", cascade="all, delete-orphan")


class Turn(Base):
    """Individual dialogue turns within a conversation."""
    __tablename__ = "turns"

    id = Column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    conversation_id = Column(PG_UUID(as_uuid=True), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    user_text = Column(Text, nullable=False)
    assistant_text = Column(Text, nullable=False)
    audio_path = Column(String(1024), nullable=True)
    interrupted = Column(Boolean, default=False)

    conversation = relationship("Conversation", back_populates="turns")
    tool_calls = relationship("ToolCall", back_populates="turn", order_by="ToolCall.timestamp", cascade="all, delete-orphan")


class ToolCall(Base):
    """Tool execution audit logs."""
    __tablename__ = "tool_calls"

    id = Column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    turn_id = Column(PG_UUID(as_uuid=True), ForeignKey("turns.id", ondelete="CASCADE"), nullable=False)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    tool_name = Column(String(255), nullable=False)
    arguments = Column(JSON, nullable=True)
    result = Column(Text, nullable=True)
    is_error = Column(Boolean, default=False)
    risk_level = Column(String(8), nullable=False, default="R0")  # R0, R1, R2, R3
    approved = Column(Boolean, default=True)

    turn = relationship("Turn", back_populates="tool_calls")


class StructuredMemory(Base):
    """Long-term episodic and semantic memory with pgvector embeddings."""
    __tablename__ = "structured_memories"

    id = Column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.datetime.utcnow, onupdate=datetime.datetime.utcnow)
    key = Column(String(255), nullable=False)
    value = Column(Text, nullable=False)
    # Default 384 dims for all-MiniLM-L6-v2
    embedding = Column(Vector(384), nullable=True)

    # Learning Fabric metadata
    explicit = Column(Boolean, default=False, nullable=False)
    confidence = Column(Float, default=1.0, nullable=False)
    source_turn_id = Column(PG_UUID(as_uuid=True), ForeignKey("turns.id", ondelete="SET NULL"), nullable=True)
    last_confirmed = Column(DateTime, default=datetime.datetime.utcnow, nullable=False)
    expires_at = Column(DateTime, nullable=True)
    approved = Column(Boolean, default=False, nullable=False)
    status = Column(String(32), default="candidate", nullable=False)  # candidate, active, archived
    superseded_by_id = Column(PG_UUID(as_uuid=True), ForeignKey("structured_memories.id", ondelete="SET NULL"), nullable=True)

    # Relationships
    source_turn = relationship("Turn")
    superseded_by = relationship("StructuredMemory", remote_side=[id])


class Event(Base):
    """Monotonically ordered database log of conversation & system state events."""
    __tablename__ = "events"

    id = Column(BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    device_id = Column(PG_UUID(as_uuid=True), ForeignKey("devices.id", ondelete="SET NULL"), nullable=True)
    conversation_id = Column(PG_UUID(as_uuid=True), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=True)
    event_type = Column(String(64), nullable=False)
    payload = Column(JSON, nullable=False)


class BackgroundJob(Base):
    """Durable state tracker for asynchronous arq background worker tasks."""
    __tablename__ = "background_jobs"

    id = Column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name = Column(String(100), nullable=False)
    status = Column(String(32), default="pending", nullable=False) # pending, running, success, failed, waiting_for_confirmation, waiting_external, verifying
    payload = Column(JSON, nullable=True)
    result = Column(Text, nullable=True)
    error = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.datetime.utcnow, onupdate=datetime.datetime.utcnow)

    # Autonomous job state machine additions
    plan = Column(JSON, nullable=True)
    current_step = Column(Integer, default=0, nullable=False)
    retries = Column(Integer, default=0, nullable=False)
    budget = Column(JSON, nullable=True)
    deadline = Column(DateTime, nullable=True)
    last_heartbeat = Column(DateTime, default=datetime.datetime.utcnow, nullable=False)
    step_artifacts = Column(JSON, nullable=True)


class Reminder(Base):
    """Durable scheduler database model for reminders and routines."""
    __tablename__ = "reminders"

    id = Column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    text = Column(Text, nullable=False)
    target_time = Column(DateTime, nullable=False)
    recurrence = Column(String(64), nullable=True)
    at_str = Column(String(64), nullable=True)
    timezone = Column(String(64), nullable=False, default="Asia/Kolkata")
    fired = Column(Boolean, default=False, nullable=False)
    misfire_policy = Column(String(32), default="run_late", nullable=False) # run_late, skip, ask
    created_at = Column(DateTime, default=datetime.datetime.utcnow)


class PendingConfirmation(Base):
    """Temporary storage for R2/R3 tools requiring explicit client-side confirmation."""
    __tablename__ = "pending_confirmations"

    id = Column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    tool_name = Column(String(100), nullable=False)
    args = Column(JSON, nullable=True)
    device_id = Column(PG_UUID(as_uuid=True), nullable=True)
    status = Column(String(32), default="pending", nullable=False) # pending, approved, rejected, used, expired
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    expires_at = Column(DateTime, nullable=False)


class QueuedNotification(Base):
    """Stores pending notifications for devices that are offline."""
    __tablename__ = "queued_notifications"

    id = Column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    device_id = Column(PG_UUID(as_uuid=True), ForeignKey("devices.id", ondelete="CASCADE"), nullable=False)
    text = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    delivered = Column(Boolean, default=False, nullable=False)
    delivered_at = Column(DateTime, nullable=True)

    device = relationship("Device")


# ── Friday Cognitive Runtime Kernel Tables ─────────────────────────────────────

class ExecutionRun(Base):
    """One full conversation turn's execution record in the cognitive runtime.

    Created when the kernel begins executing a compiled ExecutionPlan.
    Linked to the Conversation record via conversation_id.
    """
    __tablename__ = "execution_runs"

    id = Column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    conversation_id = Column(PG_UUID(as_uuid=True), ForeignKey("conversations.id", ondelete="SET NULL"), nullable=True)
    request_id = Column(PG_UUID(as_uuid=True), nullable=False, default=uuid.uuid4)
    source = Column(String(32), nullable=False, default="pc")       # pc, phone, phone_voice, livekit
    response_mode = Column(String(16), nullable=False, default="text")  # text, voice, both
    user_text = Column(Text, nullable=True)
    state = Column(String(32), nullable=False, default="pending")    # pending, running, completed, failed, cancelled
    model_version = Column(String(128), nullable=True)               # LLM model name used
    compiled_plan = Column(JSON, nullable=True)                      # Serialized ExecutionPlan
    started_at = Column(DateTime, default=datetime.datetime.utcnow)
    completed_at = Column(DateTime, nullable=True)
    error = Column(Text, nullable=True)
    kernel_mode = Column(String(16), nullable=True, default="shadow")  # shadow, enforce

    steps = relationship("ExecutionStepRecord", back_populates="run", cascade="all, delete-orphan")


class ExecutionStepRecord(Base):
    """One tool call within an ExecutionRun.

    Records the exact arguments, risk level, device, result, timing and
    retry count so failures can be replayed and patterns can be learned.
    """
    __tablename__ = "execution_steps"

    id = Column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    run_id = Column(PG_UUID(as_uuid=True), ForeignKey("execution_runs.id", ondelete="CASCADE"), nullable=False)
    step_id = Column(String(32), nullable=False)                     # Kernel step ID (hex12)
    tool_name = Column(String(255), nullable=False)
    arguments = Column(JSON, nullable=True)
    risk_level = Column(String(8), nullable=False, default="R0")
    device = Column(String(32), nullable=True, default="any")
    timeout_seconds = Column(Integer, nullable=False, default=30)
    run_in_background = Column(Boolean, default=False)
    result = Column(Text, nullable=True)
    error = Column(Text, nullable=True)
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)
    retries = Column(Integer, default=0)
    idempotency_key = Column(String(128), nullable=True)

    run = relationship("ExecutionRun", back_populates="steps")


class SoftwareExecutionRecord(Base):
    """Durable Work Ledger entry for a Local Software Fabric operation."""
    __tablename__ = "software_execution_records"

    id = Column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    run_id = Column(String(64), nullable=False, index=True)
    provider_id = Column(String(128), nullable=False)
    capability_id = Column(String(255), nullable=False)
    operation = Column(String(255), nullable=False)
    workspace = Column(Text, nullable=False)
    arguments = Column(JSON, nullable=True)
    status = Column(String(32), nullable=False, default="started")
    verified = Column(Boolean, nullable=False, default=False)
    evidence = Column(JSON, nullable=True)
    error = Column(Text, nullable=True)
    started_at = Column(DateTime, default=datetime.datetime.utcnow, nullable=False)
    completed_at = Column(DateTime, nullable=True)


class SoftwareIdempotencyRecord(Base):
    """Durable claim/result for a Local Software Fabric idempotency key."""
    __tablename__ = "software_idempotency_records"

    idempotency_key = Column(String(128), primary_key=True)
    request_fingerprint = Column(String(64), nullable=False)
    provider_id = Column(String(128), nullable=False)
    capability_id = Column(String(255), nullable=False)
    owner_run_id = Column(String(64), nullable=False)
    status = Column(String(32), nullable=False, default="in_progress")
    evidence = Column(JSON, nullable=True)
    error = Column(Text, nullable=True)
    claim_count = Column(Integer, nullable=False, default=1)
    lease_expires_at = Column(DateTime, nullable=False)
    created_at = Column(DateTime, default=datetime.datetime.utcnow, nullable=False)
    updated_at = Column(
        DateTime,
        default=datetime.datetime.utcnow,
        onupdate=datetime.datetime.utcnow,
        nullable=False,
    )


class ExecutionApproval(Base):
    """Tracks R2/R3 approval decisions for the kernel policy engine.

    Separate from PendingConfirmation (which is the legacy record) to allow
    independent audit trails for kernel-controlled executions.
    """
    __tablename__ = "execution_approvals"

    id = Column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    run_id = Column(PG_UUID(as_uuid=True), ForeignKey("execution_runs.id", ondelete="CASCADE"), nullable=True)
    # The one phone whose owner must biometrically approve this specific
    # action (mobile/IMPLEMENTATION_TRACKER.md M4). Nullable: rows created
    # before this column existed, or approvals not yet routed to a device.
    device_id = Column(PG_UUID(as_uuid=True), ForeignKey("devices.id", ondelete="CASCADE"), nullable=True)
    tool_name = Column(String(255), nullable=False)
    arguments = Column(JSON, nullable=True)
    risk_level = Column(String(8), nullable=False)
    status = Column(String(32), default="pending", nullable=False)  # pending, approved, rejected, expired
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    expires_at = Column(DateTime, nullable=False)
    decided_at = Column(DateTime, nullable=True)
    decision_source = Column(String(64), nullable=True)             # verbal, dashboard, phone


class ResourceSample(Base):
    """Periodic VRAM/CPU/RAM snapshot from the kernel scheduler.

    Used to detect resource pressure and make routing decisions
    (e.g. defer vision when VRAM is at 90% utilisation).
    """
    __tablename__ = "resource_samples"

    id = Column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    sampled_at = Column(DateTime, default=datetime.datetime.utcnow, nullable=False)
    vram_used_mb = Column(Float, nullable=True)
    vram_total_mb = Column(Float, nullable=True)
    ram_used_mb = Column(Float, nullable=True)
    cpu_percent = Column(Float, nullable=True)
    active_model = Column(String(128), nullable=True)
    queue_depth_p0 = Column(Integer, default=0)
    queue_depth_p1 = Column(Integer, default=0)
    queue_depth_p2 = Column(Integer, default=0)


# ── Friday NightOps Database Models ───────────────────────────────────────────

class NightSession(Base):
    """Represents an overnight autonomous execution session contract."""
    __tablename__ = "night_sessions"

    id = Column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name = Column(String(255), nullable=False)
    status = Column(String(32), default="draft", nullable=False) # draft, running, paused, completed, cancelled, safety_stopped
    starts_at = Column(DateTime, default=datetime.datetime.utcnow)
    deadline = Column(DateTime, nullable=True)
    allowed_workspaces = Column(ARRAY(String), nullable=False, default=list)
    capabilities_contract = Column(JSON, nullable=False, default=dict)
    budgets = Column(JSON, nullable=False, default=dict)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    missions = relationship("Mission", back_populates="session", cascade="all, delete-orphan")


class Mission(Base):
    """A high-level task/objective within a NightSession."""
    __tablename__ = "missions"

    id = Column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id = Column(PG_UUID(as_uuid=True), ForeignKey("night_sessions.id", ondelete="CASCADE"), nullable=False)
    title = Column(String(255), nullable=False)
    type = Column(String(32), nullable=False) # code, research, health_audit
    status = Column(String(32), default="draft", nullable=False) # draft, ready, running, verifying, completed, blocked, failed, cancelled
    priority = Column(Integer, default=0, nullable=False)
    objective = Column(Text, nullable=False)
    acceptance_criteria = Column(ARRAY(String), nullable=False, default=list)
    git_config = Column(JSON, nullable=True)
    retry_budget = Column(JSON, nullable=True)
    current_attempt = Column(Integer, default=0, nullable=False)
    current_replan = Column(Integer, default=0, nullable=False)
    lease_owner = Column(String(255), nullable=True)
    lease_expires_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    session = relationship("NightSession", back_populates="missions")
    steps = relationship("MissionStep", back_populates="mission", cascade="all, delete-orphan")
    artifacts = relationship("MissionArtifact", back_populates="mission", cascade="all, delete-orphan")


class MissionStep(Base):
    """An individual step in a mission execution plan."""
    __tablename__ = "mission_steps"

    id = Column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    mission_id = Column(PG_UUID(as_uuid=True), ForeignKey("missions.id", ondelete="CASCADE"), nullable=False)
    step_number = Column(Integer, nullable=False)
    summary = Column(Text, nullable=True)
    status = Column(String(32), default="pending", nullable=False) # pending, running, completed, failed
    input_context = Column(Text, nullable=True)
    tool_name = Column(String(255), nullable=True)
    tool_args = Column(JSON, nullable=True)
    started_at = Column(DateTime, default=datetime.datetime.utcnow)
    completed_at = Column(DateTime, nullable=True)
    evidence = Column(JSON, nullable=True)

    mission = relationship("Mission", back_populates="steps")
    attempts = relationship("StepAttempt", back_populates="step", cascade="all, delete-orphan")


class StepAttempt(Base):
    """An individual execution attempt for a specific mission step."""
    __tablename__ = "step_attempts"

    id = Column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    step_id = Column(PG_UUID(as_uuid=True), ForeignKey("mission_steps.id", ondelete="CASCADE"), nullable=False)
    attempt_number = Column(Integer, nullable=False)
    started_at = Column(DateTime, default=datetime.datetime.utcnow)
    completed_at = Column(DateTime, nullable=True)
    raw_output = Column(Text, nullable=True)
    error_message = Column(Text, nullable=True)
    classification = Column(String(64), nullable=True)
    tokens_used = Column(Integer, default=0)

    step = relationship("MissionStep", back_populates="attempts")


class MissionArtifact(Base):
    """Durable files/reports generated by an autonomous mission."""
    __tablename__ = "mission_artifacts"

    id = Column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    mission_id = Column(PG_UUID(as_uuid=True), ForeignKey("missions.id", ondelete="CASCADE"), nullable=False)
    path = Column(String(1024), nullable=False)
    type = Column(String(64), nullable=False) # diff, report, log
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    mission = relationship("Mission", back_populates="artifacts")


class SystemHealthSample(Base):
    """Monitored system metric snapshots."""
    __tablename__ = "system_health_samples"

    id = Column(BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    cpu_load = Column(Float, nullable=True)
    ram_used_pct = Column(Float, nullable=True)
    gpu_temp_c = Column(Float, nullable=True)
    vram_used_mb = Column(Float, nullable=True)
    disk_free_gb = Column(Float, nullable=True)


class NotificationOutbox(Base):
    """Durable outbox for critical Telegram notifications."""
    __tablename__ = "notification_outbox"

    id = Column(PG_UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    title = Column(String(255), nullable=False)
    body = Column(Text, nullable=False)
    status = Column(String(32), default="pending", nullable=False) # pending, sent, failed
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    sent_at = Column(DateTime, nullable=True)


async def init_db():
    """Create all tables in the database. Registers the vector extension first."""
    from sqlalchemy import text
    async with get_engine().begin() as conn:
        # Create vector extension if not exists
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)
        # Base.metadata.create_all only creates tables that don't exist yet —
        # it never alters an EXISTING table's columns. There's no formal
        # migration tool in this project, so new nullable columns on
        # already-live tables (like devices, which predates public_key) are
        # applied here instead, guarded so this is safe to run on every boot.
        await conn.execute(text(
            "ALTER TABLE devices ADD COLUMN IF NOT EXISTS public_key TEXT"
        ))
        await conn.execute(text(
            "ALTER TABLE devices ALTER COLUMN device_key DROP NOT NULL"
        ))
        await conn.execute(text(
            "ALTER TABLE execution_approvals ADD COLUMN IF NOT EXISTS device_id UUID "
            "REFERENCES devices(id) ON DELETE CASCADE"
        ))
