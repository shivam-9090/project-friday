from __future__ import annotations

import sys
import uuid
from pathlib import Path
from unittest.mock import MagicMock

# Add backend and workspace root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))
sys.path.append(str(ROOT_DIR))

import pytest
from friday_core.database import run_db_sync, async_session_maker, StructuredMemory
from friday.memory import Memory


def test_structured_memory_fabric_promotion(tmp_path):
    # Setup mock configuration
    cfg = MagicMock()
    cfg._root = str(ROOT_DIR)
    cfg.memory.obsidian_vault = str(tmp_path / "vault")
    cfg.memory.notes_subfolder = "friday-memories"
    cfg.memory.chroma_path = str(tmp_path / "chroma")
    cfg.memory.recall_k = 4
    
    # Initialize Memory
    mem = Memory(cfg)
    
    # Define an async clean and setup database sequence
    async def run_test():
        from chromadb.utils import embedding_functions
        default_ef = embedding_functions.DefaultEmbeddingFunction()
        emb = list(default_ef(["preference"])[0])

        async with async_session_maker() as session:
            # 1. Insert a candidate fact
            candidate_id = uuid.uuid4()
            c_mem = StructuredMemory(
                id=candidate_id,
                key="test_key::0",
                value="candidate user preference: prefers tabs over spaces",
                embedding=emb,
                status="candidate",
                approved=False
            )
            
            # 2. Insert an active fact
            active_id = uuid.uuid4()
            a_mem = StructuredMemory(
                id=active_id,
                key="test_key::1",
                value="active user preference: likes dark theme",
                embedding=emb,
                status="active",
                approved=True
            )
            
            session.add(c_mem)
            session.add(a_mem)
            await session.commit()
            
            return candidate_id, active_id

    candidate_uuid, active_uuid = run_db_sync(run_test())
    
    try:
        # Verify recall only fetches active facts, not candidate facts
        hits = mem.recall("preference")
        assert any("likes dark theme" in h for h in hits)
        assert not any("prefers tabs over spaces" in h for h in hits)
        
        # Promote candidate fact to active
        success = mem.verify_and_promote_memory(candidate_uuid, approved=True)
        assert success is True
        
        # Verify recall now fetches the newly active/approved fact
        hits_after = mem.recall("preference")
        assert any("prefers tabs over spaces" in h for h in hits_after)
        
    finally:
        # Clean up database test records
        async def clean_db():
            from sqlalchemy import delete
            async with async_session_maker() as session:
                await session.execute(delete(StructuredMemory).where(StructuredMemory.id.in_([candidate_uuid, active_uuid])))
                await session.commit()
        run_db_sync(clean_db())
