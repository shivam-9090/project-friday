"""friday_core/kernel/fvpu/program.py

FBCProgram — the compiled Friday bytecode program container.

A program is a list of FBCInstructions with metadata:
    name        — workflow identifier (e.g. 'start_work_mode')
    version     — integer version (invalidated on tool schema change)
    requires    — list of capability strings ('pc.control', 'phone.sms')
    inputs_spec — declared input variables and their types
    instructions — ordered list of FBCInstructions
    signature   — HMAC-SHA256 of the serialized body (prevents tampering)

Storage format: MessagePack (.fbc files) — compact, fast, debuggable.
Human-readable source can be YAML (compiled to .fbc by the FBC compiler).

File layout:
    compiled/
    ├── start_work_mode.fbc
    ├── morning_brief.fbc
    └── focus_session.fbc
"""
from __future__ import annotations

import hashlib
import hmac
import os
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import msgpack
    _HAS_MSGPACK = True
except ImportError:
    _HAS_MSGPACK = False

from friday_core.kernel.fvpu.opcodes import FBCInstruction, Opcode


# ── Magic header for .fbc files ────────────────────────────────────────────────
#
# 4 bytes magic: b'\xFBCO' (Friday ByteCode One)
# 2 bytes version: uint16 big-endian
#
FBC_MAGIC = b"\xFBCO\x00"
FBC_FORMAT_VERSION = 1


# ── Program dataclass ──────────────────────────────────────────────────────────

@dataclass
class FBCProgram:
    """A compiled Friday bytecode program.

    Attributes:
        name:          Workflow name used for FastPath lookup and logs.
        version:       Workflow version; incremented when tool schemas change.
        requires:      Capability gates checked before execution begins.
        inputs_spec:   {name: {"type": str, "required": bool, "default": Any}}
        instructions:  Ordered list of FBCInstruction to execute.
        created_at:    Unix timestamp of compilation (for cache expiry).
        policy_version: Policy engine version at compile time (invalidates cache).
        tool_schema_hash: Hash of tool schemas at compile time.
        compile_snapshot: Immutable compile evidence embedded in the signed body.
        signature:     HMAC-SHA256 of the serialized body (set on save, verified on load).
    """
    name: str
    version: int = 1
    requires: list[str] = field(default_factory=list)
    inputs_spec: dict[str, dict] = field(default_factory=dict)
    instructions: list[FBCInstruction] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    policy_version: str = "1"
    tool_schema_hash: str = ""
    compile_snapshot: dict[str, Any] | None = None
    signature: str = ""

    # ── Instruction accessors ─────────────────────────────────────────────

    def add(self, instr: FBCInstruction) -> None:
        self.instructions.append(instr)

    def __len__(self) -> int:
        return len(self.instructions)

    def __iter__(self):
        return iter(self.instructions)

    # ── Serialization ─────────────────────────────────────────────────────

    def _body_dict(self) -> dict:
        """The canonical serializable body (used for both storage and signing)."""
        body = {
            "name": self.name,
            "version": self.version,
            "requires": self.requires,
            "inputs_spec": self.inputs_spec,
            "instructions": [i.to_dict() for i in self.instructions],
            "created_at": self.created_at,
            "policy_version": self.policy_version,
            "tool_schema_hash": self.tool_schema_hash,
        }
        # Omit the field for programs created by the older format so their
        # existing signatures remain verifiable after this metadata addition.
        if self.compile_snapshot is not None:
            body["compile_snapshot"] = self.compile_snapshot
        return body

    def _compute_signature(self, secret: str = "") -> str:
        """HMAC-SHA256 of the msgpack-encoded body."""
        body = self._body_dict()
        if _HAS_MSGPACK:
            raw = msgpack.packb(body, use_bin_type=True)
        else:
            import json
            raw = json.dumps(body, sort_keys=True).encode()
        key = (secret or os.getenv("FRIDAY_FBC_SECRET", "friday-fbc-dev")).encode()
        return hmac.new(key, raw, hashlib.sha256).hexdigest()

    def sign(self, secret: str = "") -> None:
        """Sign this program in-place."""
        self.signature = self._compute_signature(secret)

    def verify_signature(self, secret: str = "") -> bool:
        """Verify the stored signature matches the body."""
        if not self.signature:
            return False
        expected = self._compute_signature(secret)
        return hmac.compare_digest(self.signature, expected)

    # ── Save / Load ───────────────────────────────────────────────────────

    def save(self, path: str | Path, secret: str = "") -> None:
        """Save this program to a .fbc file (MessagePack binary)."""
        self.sign(secret)
        full = {
            "body": self._body_dict(),
            "signature": self.signature,
            "fbc_format": FBC_FORMAT_VERSION,
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if _HAS_MSGPACK:
            raw = FBC_MAGIC + struct.pack(">H", FBC_FORMAT_VERSION) + msgpack.packb(full, use_bin_type=True)
        else:
            import json
            raw = FBC_MAGIC + struct.pack(">H", FBC_FORMAT_VERSION) + json.dumps(full).encode()
        path.write_bytes(raw)

    @classmethod
    def load(cls, path: str | Path, secret: str = "", verify: bool = True) -> "FBCProgram":
        """Load and optionally verify a .fbc file."""
        path = Path(path)
        raw = path.read_bytes()
        if not raw.startswith(FBC_MAGIC):
            raise ValueError(f"Not a valid .fbc file: {path}")
        # skip 4-byte magic + 2-byte format version
        payload = raw[6:]
        if _HAS_MSGPACK:
            full = msgpack.unpackb(payload, raw=False)
        else:
            import json
            full = json.loads(payload.decode())

        body = full["body"]
        sig = full.get("signature", "")

        instructions = [FBCInstruction.from_dict(i) for i in body.get("instructions", [])]
        prog = cls(
            name=body["name"],
            version=body.get("version", 1),
            requires=body.get("requires", []),
            inputs_spec=body.get("inputs_spec", {}),
            instructions=instructions,
            created_at=body.get("created_at", 0.0),
            policy_version=body.get("policy_version", "1"),
            tool_schema_hash=body.get("tool_schema_hash", ""),
            compile_snapshot=body.get("compile_snapshot"),
            signature=sig,
        )
        if verify and not prog.verify_signature(secret):
            raise ValueError(f"FBC signature verification failed for: {path}")
        return prog

    # ── In-memory serialization (Redis cache) ─────────────────────────────

    def to_bytes(self, secret: str = "") -> bytes:
        """Serialize to raw bytes for Redis storage."""
        self.sign(secret)
        full = {
            "body": self._body_dict(),
            "signature": self.signature,
            "fbc_format": FBC_FORMAT_VERSION,
        }
        if _HAS_MSGPACK:
            return FBC_MAGIC + struct.pack(">H", FBC_FORMAT_VERSION) + msgpack.packb(full, use_bin_type=True)
        else:
            import json
            return FBC_MAGIC + struct.pack(">H", FBC_FORMAT_VERSION) + json.dumps(full).encode()

    @classmethod
    def from_bytes(cls, raw: bytes, secret: str = "", verify: bool = True) -> "FBCProgram":
        """Deserialize from raw bytes (Redis cache)."""
        if not raw.startswith(FBC_MAGIC):
            raise ValueError("Invalid FBC bytes: missing magic header")
        payload = raw[6:]
        if _HAS_MSGPACK:
            full = msgpack.unpackb(payload, raw=False)
        else:
            import json
            full = json.loads(payload.decode())

        body = full["body"]
        sig = full.get("signature", "")
        instructions = [FBCInstruction.from_dict(i) for i in body.get("instructions", [])]
        prog = cls(
            name=body["name"],
            version=body.get("version", 1),
            requires=body.get("requires", []),
            inputs_spec=body.get("inputs_spec", {}),
            instructions=instructions,
            created_at=body.get("created_at", 0.0),
            policy_version=body.get("policy_version", "1"),
            tool_schema_hash=body.get("tool_schema_hash", ""),
            compile_snapshot=body.get("compile_snapshot"),
            signature=sig,
        )
        if verify and not prog.verify_signature(secret):
            raise ValueError("FBC bytes signature verification failed")
        return prog

    # ── Cache key ─────────────────────────────────────────────────────────

    def cache_key(self, device_type: str = "pc") -> str:
        """Unique cache key for FastPath lookup.

        Invalidated when tool schemas, policy, or program version changes.
        """
        raw = f"{self.name}|{device_type}|{self.tool_schema_hash}|{self.policy_version}|{self.version}"
        return "fbc:" + hashlib.sha256(raw.encode()).hexdigest()[:24]

    # ── Summary ───────────────────────────────────────────────────────────

    def summary(self) -> str:
        call_count = sum(1 for i in self.instructions if i.op in (Opcode.CALL, Opcode.PARALLEL))
        return (
            f"FBCProgram({self.name!r} v{self.version}, "
            f"{len(self.instructions)} instructions, {call_count} tool calls)"
        )
