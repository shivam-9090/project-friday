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
from friday.persona import Persona


def test_persona_learns_explicit_and_inferred_facts(tmp_path):
    # Setup mock configuration
    cfg = MagicMock()
    cfg._root = str(ROOT_DIR)
    cfg.persona.enabled = True
    cfg.persona.auto_learn = True
    cfg.persona.dir = str(tmp_path / "persona")
    
    # Ensure folders and dummy files exist
    Path(cfg.persona.dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.persona.dir, "soul.md").write_text("# soul", encoding="utf-8")
    Path(cfg.persona.dir, "profile.md").write_text("# profile", encoding="utf-8")
    Path(cfg.persona.dir, "growth.md").write_text("# growth", encoding="utf-8")

    # Initialize Persona
    p = Persona(cfg)

    # Clean up any pre-existing learned persona memories
    async def clean_db_start():
        from sqlalchemy import delete
        async with async_session_maker() as session:
            await session.execute(delete(StructuredMemory).where(StructuredMemory.key.like("persona::learned::%")))
            await session.commit()
    run_db_sync(clean_db_start())

    # Mock chat function to return explicit and inferred facts
    mock_chat = MagicMock(return_value="+ [explicit] name: shivam\n+ [inferred] enjoys drinking tea")

    # Run learn loop
    user_text = "my name is shivam. i am coding while drinking hot tea."
    assistant_text = "nice to meet you shivam, i hope you like the tea!"
    
    total = p.learn(user_text, assistant_text, mock_chat)
    assert total == 2

    # Verify db status
    async def verify_db():
        from sqlalchemy import select
        async with async_session_maker() as session:
            stmt = select(StructuredMemory).where(StructuredMemory.key.like("persona::learned::%"))
            res = await session.execute(stmt)
            memories = res.scalars().all()
            
            explicit_m = [m for m in memories if m.explicit is True]
            inferred_m = [m for m in memories if m.explicit is False]
            
            assert len(explicit_m) == 1
            assert explicit_m[0].value == "name: shivam"
            assert explicit_m[0].status == "active"
            assert explicit_m[0].approved is True
            
            assert len(inferred_m) == 1
            assert inferred_m[0].value == "enjoys drinking tea"
            assert inferred_m[0].status == "candidate"
            assert inferred_m[0].approved is False
            
            return [m.id for m in memories]

    db_ids = run_db_sync(verify_db())

    # Clean up records
    async def clean_db():
        from sqlalchemy import delete
        async with async_session_maker() as session:
            await session.execute(delete(StructuredMemory).where(StructuredMemory.id.in_(db_ids)))
            await session.commit()
    run_db_sync(clean_db())
