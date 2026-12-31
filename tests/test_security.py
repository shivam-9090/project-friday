from __future__ import annotations

import sys
from pathlib import Path

# Add backend and workspace root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))
sys.path.append(str(ROOT_DIR))

import pytest
from unittest.mock import MagicMock

from friday_core.security import generate_pairing_code, hash_device_key, normalize_pairing_code
from friday.tools import ToolRegistry


@pytest.mark.parametrize("typed", ["148911", "FR-148911", " fr-148911 ", "148 911"])
def test_the_phone_may_send_only_the_digits(typed):
    # The app has a number keyboard. The server used to compare with "FR-148911"
    # exactly, so no phone could ever pair.
    assert normalize_pairing_code(typed) == "FR-148911"


def test_pairing_code_length():
    code = generate_pairing_code()
    assert code.startswith("FR-")
    # 3 chars ("FR-") + 6 digits = 9 chars
    assert len(code) == 9
    assert code[3:].isdigit()


def test_hash_device_key():
    key = "secret_test_key"
    hashed = hash_device_key(key)
    assert len(hashed) == 64  # SHA-256 is 64 hex chars
    assert hashed == hash_device_key(key)  # Deterministic


def test_r3_tool_blocked_by_default():
    cfg = MagicMock()
    cfg.tools.auto_approve_r3 = False
    cfg.tools.sandbox_dir = "~/friday-sandbox"
    
    registry = ToolRegistry(cfg)
    # run_shell is R3
    assert registry.get_risk_level("run_shell") == "R3"
    
    result = registry.call("run_shell", {"command": "echo test"})
    assert "classified as a high-risk R3 system operation" in result


def test_r2_tool_confirmation():
    cfg = MagicMock()
    cfg.tools.confirm_r2 = True
    cfg.tools.sandbox_dir = "~/friday-sandbox"
    
    registry = ToolRegistry(cfg)
    # phone_call is R2
    assert registry.get_risk_level("phone_call") == "R2"
    
    # 1. Try to call without confirmation keyword in user text
    registry.current_user_text = "please call shivam"
    # mock actual call function to avoid side effects
    registry._tools["phone_call"] = ({}, lambda number, contact=None: "calling")
    
    result = registry.call("phone_call", {"number": "123456"})
    assert "requires verbal confirmation" in result
    
    # 2. Try to call WITH confirmation keyword in user text
    registry.current_user_text = "yes"
    result = registry.call("phone_call", {"number": "123456"})
    assert result == "calling"


def test_is_user_confirming():
    cfg = MagicMock()
    cfg.tools.sandbox_dir = "~/friday-sandbox"
    registry = ToolRegistry(cfg)
    
    assert registry.is_user_confirming("yes") is True
    assert registry.is_user_confirming("yep") is True
    assert registry.is_user_confirming("sure") is True
    assert registry.is_user_confirming("no, wait") is False
    assert registry.is_user_confirming("can you check this okay?") is False
    assert registry.is_user_confirming("") is False
