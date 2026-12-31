"""Prompt templates in the vault must never be indexed as memory.

Retrieved memory is injected into the turn as a SYSTEM message, so an indexed
prompt template is indistinguishable from a real instruction. The vault holds
Obsidian Copilot's custom prompts, which are not notes about the user at all —
they are instructions addressed to an assistant.

Live, "can you open youtube?" recalled four of them, e.g.

    IMPORTANT: If no YouTube video context is found, remind the user to:
    1. Open a YouTube video in Web Viewer (or use @ to select a YouTube web tab)
    2. Then use this command again

and she recited that back verbatim as her answer instead of opening youtube.
On the next attempt she skipped the tool call entirely and claimed success.
This is prompt injection through the user's own note folder.

15 of the 34 indexed chunks turned out to be these templates.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "backend"))

from friday.memory import Memory  # noqa: E402


def _memory(tmp_path, exclude=None):
    m = object.__new__(Memory)
    m.vault = tmp_path
    m._skip_dirs = {
        str(d).lower() for d in
        (exclude or [".chroma", ".obsidian", ".trash", "copilot", "templates"])
    }
    return m


@pytest.mark.parametrize("rel", [
    "copilot/copilot-custom-prompts/Clip YouTube Transcript.md",
    "copilot/copilot-custom-prompts/Summarize.md",
    "templates/daily.md",
    ".obsidian/plugins/thing.md",
    ".trash/deleted-note.md",
    ".chroma/whatever.md",
])
def test_template_and_machinery_folders_are_not_memory(tmp_path, rel):
    assert _memory(tmp_path)._is_indexable(tmp_path / rel) is False


@pytest.mark.parametrize("rel", [
    "notes/some-note.md",
    "people/shivam.md",
    "projects/project-friday.md",
    "journal/2026-08-09.md",
    "learned/load-balancers.md",
    "index.md",
])
def test_real_notes_are_still_memory(tmp_path, rel):
    assert _memory(tmp_path)._is_indexable(tmp_path / rel) is True


def test_a_nested_excluded_folder_is_caught_at_any_depth(tmp_path):
    deep = tmp_path / "notes" / "archive" / "copilot" / "x.md"
    assert _memory(tmp_path)._is_indexable(deep) is False


def test_matching_is_case_insensitive(tmp_path):
    assert _memory(tmp_path)._is_indexable(tmp_path / "Copilot" / "x.md") is False
    assert _memory(tmp_path)._is_indexable(tmp_path / "Templates" / "x.md") is False


def test_a_file_outside_the_vault_is_never_indexed(tmp_path):
    assert _memory(tmp_path)._is_indexable(Path("/etc/passwd")) is False


def test_a_note_merely_NAMED_like_a_template_is_kept(tmp_path):
    """Exclusion is by FOLDER, not by filename — a real note about templates
    is still a legitimate memory."""
    assert _memory(tmp_path)._is_indexable(tmp_path / "notes" / "templates.md") is True


def test_the_walk_and_the_orphan_cleanup_use_the_same_rule(tmp_path):
    """These were two separate inline checks. If they disagree, chunks get
    indexed that the cleanup will never remove — which is exactly why the
    Copilot templates sat in the index."""
    import inspect

    src = inspect.getsource(Memory)
    assert src.count('".chroma" in event.src_path') == 0, (
        "an inline exclusion check survived; it can drift from _is_indexable"
    )
    assert src.count('".obsidian" not in md.parts') == 0
    # Every vault walk goes through the one helper.
    assert src.count("_vault_markdown()") >= 3


def test_exclusions_are_configurable(tmp_path):
    m = _memory(tmp_path, exclude=["private"])
    assert m._is_indexable(tmp_path / "private" / "diary.md") is False
    assert m._is_indexable(tmp_path / "copilot" / "x.md") is True   # not excluded now


def test_the_real_vault_no_longer_indexes_its_copilot_prompts():
    """Against the actual vault on disk."""
    from friday import config

    cfg = config.load(str(ROOT / "backend" / "config.yaml"))
    m = object.__new__(Memory)
    # Resolved exactly like Memory.__init__ does: relative to cfg._root, which
    # is backend/, NOT the repo root (obsidian_vault is "../vault").
    m.vault = Path(cfg.memory.obsidian_vault).expanduser()
    if not m.vault.is_absolute():
        m.vault = (Path(cfg._root) / cfg.memory.obsidian_vault).resolve()
    if not m.vault.exists():
        pytest.skip("vault not present")
    mm = cfg.memory
    m._skip_dirs = {
        str(d).strip().lower()
        for d in (getattr(mm, "exclude_dirs", None) or
                  [".chroma", ".obsidian", ".trash", "copilot", "templates"])
    }

    indexed = list(m._vault_markdown())
    assert indexed, "the vault walk returned nothing at all"
    assert not [p for p in indexed if "copilot" in str(p).lower()], (
        "Copilot prompt templates are still being indexed as memory"
    )
