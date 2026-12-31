"""Regression test for the MagicMock/ and ~/ pollution bug.

`unittest.mock.MagicMock` implements `__fspath__`, so an unconfigured mock
attribute doesn't raise a TypeError when handed to Path()/os.makedirs — it
silently stringifies into something like
'MagicMock/mock.tools.sandbox_dir/139...' and os.makedirs happily creates that
as a real directory in the current working directory. Three call sites did
exactly this whenever a test built a bare `cfg = MagicMock()` without setting
every path-shaped attribute:

  * ToolRegistry.__init__     -> cfg.tools.sandbox_dir
  * ToolRegistry.call()       -> cfg._root (audit log path)
  * Chief.__init__            -> cfg.chief.dir

Running the test suite from a clean checkout left `MagicMock/` and other
garbage-named directories sitting in the repo root. This test exercises the
exact unconfigured-mock shape that triggered it and asserts nothing gets
written to disk outside of real, explicit paths.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))
sys.path.append(str(ROOT_DIR))

from friday.tools import _safe_path_str as tools_safe_path_str  # noqa: E402
from friday.tools import ToolRegistry  # noqa: E402
from friday.chief import _safe_path_str as chief_safe_path_str  # noqa: E402
from friday.chief import Chief  # noqa: E402


# ── The helper itself ───────────────────────────────────────────────────────

@pytest.mark.parametrize("helper", [tools_safe_path_str, chief_safe_path_str])
def test_unconfigured_mock_attribute_is_rejected(helper):
    """This is the exact shape that produced the garbage directory names."""
    mock_path = MagicMock().tools.sandbox_dir
    assert helper(mock_path, default="fallback") == "fallback"


@pytest.mark.parametrize("helper", [tools_safe_path_str, chief_safe_path_str])
def test_real_strings_and_paths_pass_through(helper):
    assert helper("../agenda", default="x") == "../agenda"
    assert helper(Path("/tmp/x"), default="y") == str(Path("/tmp/x"))


@pytest.mark.parametrize("helper", [tools_safe_path_str, chief_safe_path_str])
def test_none_and_empty_fall_back(helper):
    assert helper(None, default="fallback") == "fallback"
    assert helper("", default="fallback") == "fallback"
    assert helper("   ", default="fallback") == "fallback"


def test_mock_fspath_would_have_silently_created_a_directory():
    """Demonstrate the underlying mechanism the helper defends against."""
    import os

    mock_path = MagicMock().tools.sandbox_dir
    # This is what os.makedirs(mock_path) would have used as the path —
    # no exception, just a garbage string that looks like a real relative path.
    fake_path = os.fspath(mock_path)
    assert fake_path.startswith("MagicMock" + os.sep), (
        "if this assumption stops holding, the bug this test guards against "
        "may already be fixed upstream in unittest.mock — re-check"
    )


# ── End-to-end: the exact construction pattern that leaked to disk ─────────

def test_toolregistry_with_unconfigured_cfg_creates_nothing_stray(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = MagicMock()   # deliberately do NOT set cfg.tools.sandbox_dir or cfg._root

    ToolRegistry(cfg)

    created = {p.name for p in tmp_path.iterdir()}
    assert not any("MagicMock" in name for name in created), (
        f"ToolRegistry created stray mock-named entries: {created}"
    )


def test_chief_with_unconfigured_cfg_creates_nothing_stray(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = MagicMock()   # deliberately do NOT set cfg.chief.dir or cfg._root
    cfg.chief.enabled = True
    cfg.llm.host = "http://localhost:11434"
    cfg.llm.model = "stub"

    chief = Chief(cfg)

    # Falls back to the shipped default ("../agenda" relative to cwd) rather
    # than a garbage mock-derived name — sane and predictable, even though the
    # exact location isn't the point of this test.
    assert chief.dir.name == "agenda"
    assert "MagicMock" not in str(chief.dir)

    for candidate in (tmp_path, tmp_path.parent):
        created = {p.name for p in candidate.iterdir()} if candidate.exists() else set()
        assert not any("MagicMock" in name for name in created), (
            f"Chief created stray mock-named entries under {candidate}: {created}"
        )

    # Clean up: the fallback path resolves outside tmp_path (mirrors the
    # shipped config's "../agenda" relative to backend/), so pytest's tmp_path
    # teardown won't remove it.
    import shutil
    if chief.dir.exists() and chief.dir.name == "agenda":
        shutil.rmtree(chief.dir, ignore_errors=True)


def test_repo_root_has_no_leftover_mock_directories():
    """Guard against the specific pollution this session cleaned up."""
    stray = [p.name for p in ROOT_DIR.iterdir() if "MagicMock" in p.name]
    assert not stray, f"stray mock-named directories in repo root: {stray}"
    assert not (ROOT_DIR / "~").exists(), "literal '~' directory in repo root"
