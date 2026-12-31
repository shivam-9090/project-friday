"""tests/kernel/fvpu/test_fastpath.py

Unit tests for FastPath components (Matcher, Cache, and Promoter).
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(ROOT_DIR / "backend"))
sys.path.insert(0, str(ROOT_DIR))

from friday_core.kernel.fastpath.matcher import FastPathMatcher
from friday_core.kernel.fastpath.cache import FastPathCache
from friday_core.kernel.fvpu.program import FBCProgram
from friday_core.kernel.fastpath.promoter import FastPathPromoter


# ── Matcher Tests ─────────────────────────────────────────────────────────────

def test_matcher_exact_matching():
    matcher = FastPathMatcher()
    matcher.register_pattern("open vscode", "open_vscode_wf")

    match = matcher.match("open vscode")
    assert match is not None
    assert match[0] == "open_vscode_wf"
    assert match[1] == {}

    # Case insensitive
    match_case = matcher.match("Open VSCode")
    assert match_case is not None
    assert match_case[0] == "open_vscode_wf"


def test_matcher_parameter_extraction():
    matcher = FastPathMatcher()
    matcher.register_pattern("start work on {project}", "work_wf")

    match = matcher.match("start work on project-friday")
    assert match is not None
    assert match[0] == "work_wf"
    assert match[1] == {"project": "project-friday"}


# ── Cache Tests ───────────────────────────────────────────────────────────────

def test_cache_disk_persistence(tmp_path):
    cache = FastPathCache(local_dir=tmp_path, secret="test_secret")
    
    prog = FBCProgram(name="dummy_prog")
    prog.sign("test_secret")

    cache.set("dummy", prog)

    # File should exist on disk
    file_path = tmp_path / "dummy.fbc"
    assert file_path.exists()

    # Load back
    loaded = cache.get("dummy")
    assert loaded is not None
    assert loaded.name == "dummy_prog"


def test_cache_redis_hit(tmp_path):
    redis_mock = MagicMock()
    redis_mock.get = AsyncMock()
    cache = FastPathCache(local_dir=tmp_path, redis_pool=redis_mock, secret="test_secret")

    prog = FBCProgram(name="redis_prog")
    prog.sign("test_secret")
    serialized_bytes = prog.to_bytes("test_secret")

    # Mock Redis get to return serialized bytes
    redis_mock.get.return_value = serialized_bytes
    loaded = cache.get("redis_key")

    assert loaded is not None
    assert loaded.name == "redis_prog"
    redis_mock.get.assert_awaited_once_with("fbc:prog:redis_key")
    # Local file shouldn't be read since Redis hit
    assert not (tmp_path / "redis_key.fbc").exists()


def test_cache_invalidates_program_compiled_for_stale_schema(tmp_path):
    cache = FastPathCache(
        local_dir=tmp_path,
        secret="test_secret",
        expected_schema_hash="current-schema",
        expected_policy_version="1",
    )
    prog = FBCProgram(name="stale", tool_schema_hash="old-schema", policy_version="1")
    prog.sign("test_secret")
    cache.set("stale", prog)

    assert cache.get("stale") is None
    assert not (tmp_path / "stale.fbc").exists()


def test_cache_invalidates_program_compiled_for_stale_policy(tmp_path):
    cache = FastPathCache(
        local_dir=tmp_path,
        secret="test_secret",
        expected_schema_hash="schema",
        expected_policy_version="2",
    )
    prog = FBCProgram(name="stale", tool_schema_hash="schema", policy_version="1")
    prog.sign("test_secret")
    cache.set("stale", prog)

    assert cache.get("stale") is None


def test_promoter_collapses_attempt_rows_into_one_logical_step():
    records = [
        SimpleNamespace(step_id="one", retries=0, result=None),
        SimpleNamespace(step_id="one", retries=1, result="recovered"),
        SimpleNamespace(step_id="two", retries=0, result="done"),
    ]

    collapsed = FastPathPromoter._collapse_retry_attempts(records)

    assert [record.step_id for record in collapsed] == ["one", "two"]
    assert collapsed[0].result == "recovered"
