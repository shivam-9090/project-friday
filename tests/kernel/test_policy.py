"""tests/kernel/test_policy.py

Unit tests for the PolicyEngine.

Tests verify:
- R0 tools are always allowed
- R1 tools are allowed (logged)
- R2 tools require verbal confirmation or DB approval
- R3 tools are blocked by default
- R3 tools are allowed when AUTO_APPROVE_R3 is set
- Verbal confirmation works for R2 (and Hindi phrases)
- Phone source cannot bypass PC-only restrictions (integration with compiler)
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR / "backend"))
sys.path.insert(0, str(ROOT_DIR))

from friday_core.kernel.models import ExecutionStep
from friday_core.kernel.policy import PolicyEngine, PolicyDecision


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_step(tool: str, risk: str, device: str = "any") -> ExecutionStep:
    return ExecutionStep(tool=tool, arguments={}, risk=risk, device=device)


def _make_policy(auto_approve_r3: bool = False, confirm_r2: bool = True) -> PolicyEngine:
    """Build a PolicyEngine with mocked config."""
    cfg = MagicMock()
    cfg.tools.auto_approve_r3 = auto_approve_r3
    cfg.tools.confirm_r2 = confirm_r2
    return PolicyEngine(cfg)


# ── R0 ────────────────────────────────────────────────────────────────────────

def test_r0_always_allowed():
    policy = _make_policy()
    step = _make_step("get_time", "R0")
    result = policy.check(step)
    assert result.allowed
    assert result.decision == PolicyDecision.ALLOW


# ── R1 ────────────────────────────────────────────────────────────────────────

def test_r1_always_allowed():
    policy = _make_policy()
    step = _make_step("take_note", "R1")
    result = policy.check(step)
    assert result.allowed
    assert "R1" in result.reason


def test_policy_snapshot_version_fingerprints_active_settings():
    default = _make_policy(auto_approve_r3=False, confirm_r2=True).snapshot_config()
    relaxed = _make_policy(auto_approve_r3=True, confirm_r2=False).snapshot_config()

    assert default["version"].startswith(f"{PolicyEngine.VERSION}:")
    assert default["version"] != relaxed["version"]
    assert default["confirm_r2"] is True
    assert default["auto_approve_r3"] is False


# ── R2 ────────────────────────────────────────────────────────────────────────

def test_r2_blocked_without_confirmation():
    policy = _make_policy(confirm_r2=True)
    step = _make_step("open_app", "R2")
    # No verbal confirmation, no confirmation_id → needs approval
    with patch.object(PolicyEngine, "_create_pending_confirmation", return_value="fake-cid"):
        result = policy.check(step, user_text="play spotify")
    assert result.decision == PolicyDecision.NEEDS_APPROVAL
    assert result.confirmation_id == "fake-cid"


def test_r2_allowed_with_verbal_yes():
    policy = _make_policy(confirm_r2=True)
    step = _make_step("open_app", "R2")
    result = policy.check(step, user_text="yes")
    assert result.allowed


def test_r2_allowed_with_verbal_ok():
    policy = _make_policy(confirm_r2=True)
    step = _make_step("open_app", "R2")
    result = policy.check(step, user_text="ok go ahead")
    assert result.allowed


def test_r2_allowed_with_hindi_haan():
    policy = _make_policy(confirm_r2=True)
    step = _make_step("open_app", "R2")
    result = policy.check(step, user_text="haan kar do")
    assert result.allowed


def test_r2_not_confirmed_by_long_message():
    """Long messages are not treated as verbal confirmation."""
    policy = _make_policy(confirm_r2=True)
    step = _make_step("open_app", "R2")
    with patch.object(PolicyEngine, "_create_pending_confirmation", return_value="cid-x"):
        result = policy.check(step, user_text="yes please open spotify for me and play my playlist")
    # Long message → not a simple confirmation → needs_approval
    assert result.decision == PolicyDecision.NEEDS_APPROVAL


def test_r2_allowed_when_confirm_disabled():
    policy = _make_policy(confirm_r2=False)
    step = _make_step("open_app", "R2")
    result = policy.check(step, user_text="unrelated text")
    assert result.allowed


# ── R3 ────────────────────────────────────────────────────────────────────────

def test_r3_blocked_by_default():
    policy = _make_policy(auto_approve_r3=False)
    step = _make_step("run_shell", "R3")
    with patch.object(PolicyEngine, "_create_pending_confirmation", return_value="r3-cid"):
        result = policy.check(step, user_text="delete this")
    assert result.decision == PolicyDecision.DENY
    assert "R3" in result.reason or "high-risk" in result.reason


def test_r3_allowed_with_auto_approve():
    policy = _make_policy(auto_approve_r3=True)
    step = _make_step("run_shell", "R3")
    result = policy.check(step, user_text="run tests")
    assert result.allowed
    assert "auto-approved" in result.reason


def test_r3_blocked_even_with_verbal_yes():
    """R3 should NOT be bypassed by verbal 'yes' — only DB or auto_approve."""
    policy = _make_policy(auto_approve_r3=False)
    step = _make_step("run_shell", "R3")
    with patch.object(PolicyEngine, "_create_pending_confirmation", return_value="r3-cid2"):
        result = policy.check(step, user_text="yes")
    # R3 requires explicit DB approval, not verbal
    assert result.decision == PolicyDecision.DENY


# ── env-var based config ──────────────────────────────────────────────────────

def test_r3_auto_approve_via_env(monkeypatch):
    monkeypatch.setenv("AUTO_APPROVE_R3", "true")
    policy = PolicyEngine(cfg=None)  # no cfg object → reads from env
    step = _make_step("run_shell", "R3")
    result = policy.check(step)
    assert result.allowed


def test_r3_default_blocked_via_env(monkeypatch):
    monkeypatch.setenv("AUTO_APPROVE_R3", "false")
    policy = PolicyEngine(cfg=None)
    step = _make_step("run_shell", "R3")
    with patch.object(PolicyEngine, "_create_pending_confirmation", return_value="env-cid"):
        result = policy.check(step)
    assert result.decision == PolicyDecision.DENY
