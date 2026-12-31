"""friday_core/kernel/policy.py

The Friday Policy Engine.

Takes a compiled ExecutionStep and decides:
- Is execution allowed right now?
- Does it need approval?
- If approval is pending, what token was issued?

Policy is separate from the Compiler so that:
- Compiler is purely structural (syntax)
- Policy is purely behavioral (runtime permissions)

Policy reads from env vars, config and the PendingConfirmation DB table.
It never executes tools itself.

Policy rules (from kernel.build.md):
    R0: always allowed
    R1: allowed; action logged
    R2: requires verbal confirmation token or DB-approved confirmation
    R3: blocked unless AUTO_APPROVE_R3 env var or DB approval exists
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from enum import Enum
from typing import Any


class PolicyDecision(str, Enum):
    ALLOW = "allow"
    DENY = "deny"
    NEEDS_APPROVAL = "needs_approval"


@dataclass
class PolicyResult:
    """Result of a policy check on one ExecutionStep."""
    decision: PolicyDecision
    reason: str = ""
    confirmation_id: str | None = None

    @property
    def allowed(self) -> bool:
        return self.decision == PolicyDecision.ALLOW


# ── Constants ──────────────────────────────────────────────────────────────────

import re

# Single-word confirmations. Matched against individual tokens.
# NOTE: bare "please" is deliberately absent — "please call shivam" is an
# instruction, not consent, and treating it as consent silently auto-approves
# the very R2 action the user was about to be asked about.
_CONFIRMATION_WORDS = frozenset({
    "yes", "y", "yeah", "yep", "yup", "sure", "ok", "okay", "confirm",
    "proceed", "affirmative",
    "haan", "ha", "karo", "bilkul",      # Hindi
    "haa",                                # Gujarati/Hindi
})

# Multi-word confirmations. Matched as phrases against the whole utterance —
# checking these token-by-token can never match, which is what used to happen.
_CONFIRMATION_PHRASES = (
    "do it", "go ahead", "go for it", "carry on", "get on with it",
    "sounds good", "yes please", "please do", "make it so",
    "kar do", "theek hai", "chalo karo", "haan karo", "thik hai",
)

# Cheap guard against "no, don't do it" being read as consent.
_NEGATION_RE = re.compile(
    r"\b(no|nope|nah|don'?t|do not|stop|cancel|abort|never|nahi|mat)\b"
)

_PUNCT_RE = re.compile(r"[^\w\s']+")

# An utterance longer than this is a real instruction, not a bare "yes".
_MAX_CONFIRMATION_WORDS = 4


def _user_is_confirming(user_text: str) -> bool:
    """True when the user's message is a short, unambiguous verbal confirmation.

    Deliberately conservative — this gates R2 side-effecting tools:
      - punctuation is stripped so "yes, do it" and "yep!" both match;
      - multi-word phrases are matched against the whole utterance;
      - anything containing a negation is rejected outright;
      - anything longer than a few words is treated as an instruction, not consent.
    """
    text = _PUNCT_RE.sub(" ", (user_text or "").lower())
    text = " ".join(text.split())
    if not text:
        return False

    # "no, don't do it" contains "do it" — never read that as consent.
    if _NEGATION_RE.search(text):
        return False

    words = text.split()
    if len(words) > _MAX_CONFIRMATION_WORDS:
        return False

    if any(phrase in text for phrase in _CONFIRMATION_PHRASES):
        return True
    return any(w in _CONFIRMATION_WORDS for w in words)


# Kept as the public name so callers outside the kernel can share one
# implementation instead of maintaining a second divergent copy.
user_is_confirming = _user_is_confirming


# ── Policy Engine ──────────────────────────────────────────────────────────────

class PolicyEngine:
    """Evaluates whether a compiled ExecutionStep may be executed.

    Configuration is read from the cfg object (OmegaConf / dataclass) and
    environment variables at construction time so the policy is consistent
    across a single backend lifetime.
    """

    VERSION = "1"

    def __init__(self, cfg: Any = None):
        """
        Args:
            cfg: Friday config object (optional). Reads:
                 cfg.tools.auto_approve_r3 (bool)
                 cfg.tools.confirm_r2 (bool)
        """
        self._auto_approve_r3 = self._read_bool(cfg, "auto_approve_r3", "AUTO_APPROVE_R3", False)
        self._confirm_r2 = self._read_bool(cfg, "confirm_r2", "FRIDAY_CONFIRM_R2", True)

    def snapshot_config(self) -> dict[str, bool | str]:
        """Return the non-secret settings that define this policy instance."""
        contract = {
            "confirm_r2": self._confirm_r2,
            "auto_approve_r3": self._auto_approve_r3,
        }
        encoded = json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()
        return {
            "version": f"{self.VERSION}:{hashlib.sha256(encoded).hexdigest()[:12]}",
            **contract,
        }

    @staticmethod
    def _read_bool(cfg: Any, attr: str, env_var: str, default: bool) -> bool:
        if cfg is not None:
            tools_cfg = getattr(cfg, "tools", None)
            if tools_cfg is not None and hasattr(tools_cfg, attr):
                return bool(getattr(tools_cfg, attr))
        return os.getenv(env_var, str(default)).lower() in ("true", "1", "yes")

    # ── Main check ────────────────────────────────────────────────────────

    def check(
        self,
        step,          # ExecutionStep
        user_text: str = "",
        source: str = "pc",
    ) -> PolicyResult:
        """Evaluate policy for a single ExecutionStep.

        Returns:
            PolicyResult with .allowed, .decision, .reason, .confirmation_id
        """
        risk = step.risk
        name = step.tool

        # R0 — always allow
        if risk == "R0":
            return PolicyResult(PolicyDecision.ALLOW, "R0: read-only, always allowed")

        # R1 — allow with logging
        if risk == "R1":
            return PolicyResult(PolicyDecision.ALLOW, f"R1: '{name}' logged, proceeding")

        # R2 — verbal or DB confirmation
        if risk == "R2":
            if not self._confirm_r2:
                return PolicyResult(PolicyDecision.ALLOW, "R2: confirmation disabled by config")
            if _user_is_confirming(user_text):
                return PolicyResult(PolicyDecision.ALLOW, "R2: verbal confirmation received")
            # Check DB confirmation token in arguments
            conf_id = step.arguments.get("confirmation_id")
            if conf_id:
                err = self._check_db_confirmation(conf_id, name)
                if err is None:
                    return PolicyResult(PolicyDecision.ALLOW, "R2: DB confirmation approved")
                return PolicyResult(PolicyDecision.DENY, f"R2 DB approval failed: {err}")
            # Issue a pending confirmation token
            cid = self._create_pending_confirmation(name, step.arguments)
            return PolicyResult(
                PolicyDecision.NEEDS_APPROVAL,
                reason=(
                    f"Tool '{name}' requires confirmation. "
                    f"Ask the user if you should proceed, then retry with confirmation_id."
                ),
                confirmation_id=cid,
            )

        # R3 — blocked by default
        if risk == "R3":
            if self._auto_approve_r3:
                return PolicyResult(PolicyDecision.ALLOW, "R3: auto-approved by config")
            conf_id = step.arguments.get("confirmation_id")
            if conf_id:
                err = self._check_db_confirmation(conf_id, name)
                if err is None:
                    return PolicyResult(PolicyDecision.ALLOW, "R3: DB confirmation approved")
                return PolicyResult(PolicyDecision.DENY, f"R3 DB approval failed: {err}")
            cid = self._create_pending_confirmation(name, step.arguments)
            return PolicyResult(
                PolicyDecision.DENY,
                reason=(
                    f"Tool '{name}' is a high-risk R3 system operation. "
                    f"Explicit local approval is required. REQUIRES_CONFIRMATION:{cid}"
                ),
                confirmation_id=cid,
            )

        return PolicyResult(PolicyDecision.DENY, f"Unknown risk level: {risk}")

    # ── DB Helpers (synchronous wrappers) ─────────────────────────────────

    @staticmethod
    def _check_db_confirmation(conf_id: str, tool_name: str) -> str | None:
        """Returns None if confirmation is valid, or an error string.

        Deliberately does NOT mark the confirmation "used" here. This check
        also runs from ExecutionKernel: in enforce mode it gates execution,
        which then proceeds to the REAL dispatch through
        ToolRegistry.call() — which has its own separate, authoritative
        one-time-use check on the SAME row. In shadow mode ToolRegistry.call()
        runs FIRST as the real, authoritative path, and this check runs
        afterward purely for logging. Either way, if this method also
        consumed the token, a legitimately-approved confirmation_id would be
        marked "used" before the layer that actually needs to see "approved"
        gets to it — silently breaking the whole retry-with-confirmation_id
        flow. Consumption belongs solely to the dispatcher that really runs
        the tool, so "used" (already consumed by that dispatcher) is treated
        as just as valid as "approved" here.
        """
        async def _check():
            import datetime
            import uuid as _uuid
            from friday_core.database import async_session_maker, PendingConfirmation
            from sqlalchemy import select

            try:
                uid = _uuid.UUID(conf_id)
            except ValueError:
                return "invalid confirmation ID format"
            async with async_session_maker() as session:
                stmt = select(PendingConfirmation).where(PendingConfirmation.id == uid)
                res = await session.execute(stmt)
                c = res.scalar_one_or_none()
                if not c:
                    return "confirmation ID not found"
                if c.status not in ("approved", "used"):
                    return f"confirmation status is '{c.status}', not 'approved'"
                if c.expires_at < datetime.datetime.utcnow():
                    c.status = "expired"
                    await session.commit()
                    return "confirmation ID has expired"
                if c.tool_name != tool_name:
                    return "confirmation tool name mismatch"
                return None

        from friday_core.database import run_db_sync
        return run_db_sync(_check())

    @staticmethod
    def _create_pending_confirmation(tool_name: str, args: dict) -> str:
        """Creates a PendingConfirmation record and returns its ID string."""
        async def _create():
            import datetime
            from friday_core.database import async_session_maker, PendingConfirmation
            clean_args = {k: v for k, v in (args or {}).items() if k != "confirmation_id"}
            async with async_session_maker() as session:
                c = PendingConfirmation(
                    tool_name=tool_name,
                    args=clean_args,
                    status="pending",
                    expires_at=datetime.datetime.utcnow() + datetime.timedelta(minutes=5),
                )
                session.add(c)
                await session.commit()
                return str(c.id)

        from friday_core.database import run_db_sync
        return run_db_sync(_create())
