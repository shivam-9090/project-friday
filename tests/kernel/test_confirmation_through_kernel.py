"""tests/kernel/test_confirmation_through_kernel.py

An R2/R3 tool approved via confirmation_id and retried through
ExecutionKernel in enforce mode used to get its one-time confirmation token
consumed TWICE:

  1. ExecutionKernel._enforce_execute() runs PolicyEngine.check(), which sees
     the confirmation_id, validates it's "approved", marks it "used", and
     returns ALLOW.
  2. Execution then proceeds to StepExecutor -> LegacyToolAdapter ->
     ToolRegistry.call() — which has its OWN, separate R2/R3 gate (needed
     because in shadow mode / with no kernel at all, ToolRegistry.call() is
     the SOLE enforcement mechanism). That gate re-reads the SAME
     confirmation_id from the still-unmodified arguments and finds it
     already "used" (not "approved") — and rejects a tool call the kernel
     had JUST approved.

Net effect: the confirmation_id retry flow ("ask the user, get DB approval
elsewhere, retry with confirmation_id") was completely broken in enforce
mode — it always failed with a confusing "not approved" error, regardless of
real approval.
"""
from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path
from unittest.mock import MagicMock

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR / "backend"))
sys.path.insert(0, str(ROOT_DIR))

import pytest
from friday.tools import ToolRegistry
from friday_core.database import run_db_sync, async_session_maker, PendingConfirmation
from friday_core.kernel.models import TurnContext
from friday_core.kernel.runtime import ExecutionKernel


def _make_registry(tool_name: str, fn, risk: str = "R2") -> ToolRegistry:
    cfg = MagicMock()
    cfg._root = str(ROOT_DIR)
    cfg.tools.confirm_r2 = True
    cfg.tools.auto_approve_r3 = False
    cfg.tools.sandbox_dir = "~/friday-sandbox"
    registry = ToolRegistry(cfg)
    # These tests are about the R2 confirmation_id MECHANISM, not about which
    # tools happen to be R2. open_url is used because it is registered by
    # default with a real schema; its own classification has since been
    # lowered to R1 (launching something the user asked for should not need
    # confirmation every time — see test_launch_tools_are_not_gated.py), so
    # pin the risk here rather than depending on the live classification.
    _real_risk = registry.get_risk_level
    registry.get_risk_level = (  # type: ignore[method-assign]
        lambda name, _r=_real_risk: risk if name == tool_name else _r(name)
    )
    # Swap in a fake implementation but keep the REAL schema — the kernel's
    # compiler/registry need a real {"function": {"name": ...}} schema to
    # recognize the tool at all; a bare {} schema (easy mistake) makes the
    # compiler reject it as "unknown tool" before policy ever runs.
    existing_schema, _ = registry._tools[tool_name]
    registry._tools[tool_name] = (existing_schema, fn)
    return registry


async def _approve(cid: uuid.UUID):
    from sqlalchemy import update
    async with async_session_maker() as session:
        await session.execute(
            update(PendingConfirmation).where(PendingConfirmation.id == cid).values(status="approved")
        )
        await session.commit()


async def _cleanup(cid: uuid.UUID):
    from sqlalchemy import delete
    async with async_session_maker() as session:
        await session.execute(delete(PendingConfirmation).where(PendingConfirmation.id == cid))
        await session.commit()


@pytest.fixture
def enforce_mode():
    old = os.environ.get("FRIDAY_KERNEL_MODE")
    os.environ["FRIDAY_KERNEL_MODE"] = "enforce"
    yield
    if old is None:
        os.environ.pop("FRIDAY_KERNEL_MODE", None)
    else:
        os.environ["FRIDAY_KERNEL_MODE"] = old


def test_r2_confirmation_id_retry_actually_executes_in_enforce_mode(enforce_mode):
    calls = []
    registry = _make_registry("open_url", lambda url: calls.append(url) or f"opened {url}")
    kernel = ExecutionKernel(tools=registry)

    # 1. First attempt, no verbal consent, no confirmation_id -> NEEDS_APPROVAL
    first = kernel.execute_tool_sync(
        tool="open_url", arguments={"url": "https://example.com"},
        context=TurnContext(source="pc", user_text="please open that site"),
    )
    assert "REQUIRES_CONFIRMATION:" in first or "confirmation" in first.lower(), first
    cid_str = first.split("REQUIRES_CONFIRMATION:")[-1].strip()
    cid = uuid.UUID(cid_str)

    try:
        # 2. Approved out-of-band (e.g. via a UI), same as apps/api/main.py's
        # approve_confirmation endpoint would do.
        run_db_sync(_approve(cid))

        # 3. Retry with the now-approved confirmation_id, no verbal consent
        # this turn (that's the whole point of the confirmation_id flow).
        second = kernel.execute_tool_sync(
            tool="open_url", arguments={"url": "https://example.com", "confirmation_id": cid_str},
            context=TurnContext(source="pc", user_text=""),
        )

        assert second == "opened https://example.com", (
            f"an approved confirmation_id must actually run the tool once through the kernel "
            f"in enforce mode, got: {second!r}"
        )
        assert calls == ["https://example.com"], "the tool function itself must have been invoked exactly once"
    finally:
        run_db_sync(_cleanup(cid))


def test_unapproved_confirmation_id_is_still_rejected_in_enforce_mode(enforce_mode):
    """Negative case for the same fix: a confirmation_id that was never
    approved (still 'pending') must still be rejected — the fix is about not
    double-consuming a VALID approval, not about loosening validation."""
    registry = _make_registry("open_url", lambda url: f"opened {url}")
    kernel = ExecutionKernel(tools=registry)

    first = kernel.execute_tool_sync(
        tool="open_url", arguments={"url": "https://example.com"},
        context=TurnContext(source="pc", user_text="please open that site"),
    )
    cid_str = first.split("REQUIRES_CONFIRMATION:")[-1].strip()
    cid = uuid.UUID(cid_str)

    try:
        # Retry immediately, WITHOUT approving it first.
        second = kernel.execute_tool_sync(
            tool="open_url", arguments={"url": "https://example.com", "confirmation_id": cid_str},
            context=TurnContext(source="pc", user_text=""),
        )
        assert "pending" in second.lower() or "not" in second.lower(), second
        assert second != "opened https://example.com"
    finally:
        run_db_sync(_cleanup(cid))


def test_replaying_an_already_used_confirmation_id_still_fails_to_execute(enforce_mode):
    """A genuine replay of an already-consumed confirmation_id must still
    fail to actually run the tool a second time — the fix relaxes the
    KERNEL's own pre-check to tolerate 'used' (so it doesn't spuriously
    reject its own successful dispatch), but the REAL one-time-consumption
    enforcement lives in ToolRegistry.call() and must remain strict."""
    calls = []
    registry = _make_registry("open_url", lambda url: calls.append(url) or f"opened {url}")
    kernel = ExecutionKernel(tools=registry)

    first = kernel.execute_tool_sync(
        tool="open_url", arguments={"url": "https://example.com"},
        context=TurnContext(source="pc", user_text="please open that site"),
    )
    cid_str = first.split("REQUIRES_CONFIRMATION:")[-1].strip()
    cid = uuid.UUID(cid_str)

    try:
        run_db_sync(_approve(cid))

        second = kernel.execute_tool_sync(
            tool="open_url", arguments={"url": "https://example.com", "confirmation_id": cid_str},
            context=TurnContext(source="pc", user_text=""),
        )
        assert second == "opened https://example.com"
        assert calls == ["https://example.com"]

        # Replay: same confirmation_id, a second, independent request.
        third = kernel.execute_tool_sync(
            tool="open_url", arguments={"url": "https://example.com", "confirmation_id": cid_str},
            context=TurnContext(source="pc", user_text=""),
        )

        assert third != "opened https://example.com", (
            "an already-consumed confirmation_id must not execute the tool a second time"
        )
        assert calls == ["https://example.com"], "the tool must not have run again on replay"
    finally:
        run_db_sync(_cleanup(cid))
