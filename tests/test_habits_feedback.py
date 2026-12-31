from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

# Add backend and workspace root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))
sys.path.append(str(ROOT_DIR))

import pytest
from friday.habits import Habits


def test_habits_feedback_and_verification_workflow(tmp_path):
    # Setup mock configuration
    cfg = MagicMock()
    cfg._root = str(ROOT_DIR)
    cfg.memory.chroma_path = str(tmp_path / "chroma_habits_test")

    # Initialize Habits memory
    habits = Habits(cfg)

    # Trace 1: Successful execution
    success_trace = [
        {"name": "view_file", "args": {"AbsolutePath": "/dummy/file.txt"}, "result": "file contents"},
        {"name": "run_command", "args": {"CommandLine": "ls"}, "result": {"exit_code": 0, "stdout": "ok"}}
    ]

    # Trace 2: Failed execution
    failed_trace = [
        {"name": "run_command", "args": {"CommandLine": "bad_cmd"}, "result": {"exit_code": 1, "stderr": "command not found"}}
    ]

    # 1. Observe first success -> verify candidate created but not hinted (hits = 1)
    habits.observe("check target folder", success_trace, "Here is the folder contents")
    assert habits.col.count() == 1

    res = habits.col.get(include=["metadatas"])
    meta = res["metadatas"][0]
    assert meta["verified"] == 1
    assert meta["hits"] == 1

    # Hint is None because hits < 2
    assert habits.hint("check target folder") is None

    # 2. Observe success a second time -> hits = 2, hint should be active
    habits.observe("check target folder", success_trace, "Here is the folder contents again")
    res = habits.col.get(include=["metadatas"])
    meta = res["metadatas"][0]
    assert meta["hits"] == 2

    # Hint should now succeed
    hint_text = habits.hint("check target folder")
    assert hint_text is not None
    assert "pattern recognized" in hint_text
    assert "view_file" in hint_text

    # 3. Observe a failed task -> verify verified = 0
    habits.observe("run bad tests", failed_trace, "Tests failed")
    res = habits.col.get(include=["metadatas"])

    # Find the failed habit record
    failed_meta = None
    for m in res["metadatas"]:
        if "bad_cmd" in m["trace"]:
            failed_meta = m
            break

    assert failed_meta is not None
    assert failed_meta["verified"] == 0

    # Verify that even with multiple hits, an unverified habit is never suggested as a hint
    habits.observe("run bad tests", failed_trace, "Tests failed again")
    assert habits.hint("run bad tests") is None

    # 4. Test negative correction feedback loop
    # Let's perform a success observation to set habits._last_habit_id
    habits.observe("check target folder", success_trace, "Here is the folder contents")
    assert habits._last_habit_id is not None

    # Now provide a negative correction trigger in hint()
    hint_after_correction = habits.hint("no, that's wrong")
    assert hint_after_correction is None

    # Verify the last habit has been demoted (hits decreased or deleted)
    res_after = habits.col.get(include=["metadatas"])
    # In this case, hits went from 3 -> 1, so it is no longer candidate for hints, and verified is set to 0
    updated_meta = None
    for m in res_after["metadatas"]:
        if "view_file" in m["trace"]:
            updated_meta = m
            break

    assert updated_meta is not None
    assert updated_meta["hits"] == 1
    assert updated_meta["verified"] == 0
