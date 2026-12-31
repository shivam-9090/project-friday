from __future__ import annotations

import sys
import uuid
import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

# Add apps/api and workspace root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))
sys.path.append(str(ROOT_DIR))

import pytest
from apps.api.main import list_confirmations, approve_confirmation
from friday.tools import ToolRegistry
from friday_core.database import run_db_sync, async_session_maker, PendingConfirmation


def test_tool_confirmation_flow():
    cfg = MagicMock()
    cfg._root = str(ROOT_DIR)
    cfg.tools.confirm_r2 = True
    cfg.tools.sandbox_dir = "~/friday-sandbox"
    
    registry = ToolRegistry(cfg)
    
    # Mock verbal check to be False
    registry.current_user_text = "please call shivam"
    
    # Mock actual tool method to verify execution
    registry._tools["phone_call"] = ({}, lambda number, contact=None: f"calling {number}")
    
    # 1. Run tool without confirmation_id -> returns REQUIRES_CONFIRMATION:<cid>
    # Since call is synchronous and uses run_db_sync internally, it executes directly!
    res = registry.call("phone_call", {"number": "12345"})
    assert "REQUIRES_CONFIRMATION:" in res
    
    cid_str = res.split("REQUIRES_CONFIRMATION:")[1].strip()
    cid = uuid.UUID(cid_str)
    
    # 2. Verify created in DB
    async def get_confirmation():
        from sqlalchemy import select
        async with async_session_maker() as session:
            stmt = select(PendingConfirmation).where(PendingConfirmation.id == cid)
            db_res = await session.execute(stmt)
            return db_res.scalar_one_or_none()
            
    conf = run_db_sync(get_confirmation())
    assert conf is not None
    assert conf.tool_name == "phone_call"
    assert conf.status == "pending"
    assert conf.args == {"number": "12345"}
    
    # 3. Test list_confirmations directly on a separate connection
    async def run_list():
        async with async_session_maker() as session:
            return await list_confirmations(session)
            
    active_list = run_db_sync(run_list())
    ids = [c.id for c in active_list]
    assert cid in ids
    
    # 4. Approve confirmation directly
    async def run_approve():
        async with async_session_maker() as session:
            return await approve_confirmation(cid, session)
            
    res_approve = run_db_sync(run_approve())
    assert res_approve == {"status": "approved"}
    
    # Verify status updated to approved in DB
    conf_after = run_db_sync(get_confirmation())
    assert conf_after.status == "approved"
    
    # 5. Call tool again with confirmation_id -> executes tool successfully!
    res_second = registry.call("phone_call", {"number": "12345", "confirmation_id": cid_str})
    assert res_second == "calling 12345"
    
    # Verify status is used in DB
    conf_final = run_db_sync(get_confirmation())
    assert conf_final.status == "used"
    
    # Clean up test records
    async def clean_db():
        from sqlalchemy import delete
        async with async_session_maker() as session:
            await session.execute(delete(PendingConfirmation))
            await session.commit()
    run_db_sync(clean_db())
