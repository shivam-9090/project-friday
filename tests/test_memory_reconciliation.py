from __future__ import annotations

import sys
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

# Add backend and workspace root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))
sys.path.append(str(ROOT_DIR))

import pytest
from friday_core.database import run_db_sync, async_session_maker, StructuredMemory
from friday.memory import Memory

# NOTE ON SAFETY: Memory._pg_indexed_paths() queries the WHOLE StructuredMemory
# table — it isn't scoped to any one vault instance, because in real usage
# there's only ever one BAYMAX vault talking to that Postgres database. In
# tests that's not true: this suite's `async_session_maker` points at the
# SAME real, shared Postgres database the actual running assistant uses
# (see friday_core.database / settings.db.async_url), not a disposable test
# DB. Calling the real reconcile_drift() un-mocked against a tiny temp vault
# would treat every unrelated real row (or another test's rows) as
# "orphaned" and DELETE it for real. Every test below that exercises
# reconcile_drift()'s orphan-clearing therefore patches `_pg_indexed_paths`
# to a small, test-controlled set instead of letting it scan the real global
# table — `_chroma_indexed_paths` needs no such patch since each test gets
# its own fresh temp Chroma directory and is never shared.


def _make_memory(tmp_path: Path) -> Memory:
    cfg = MagicMock()
    cfg._root = str(ROOT_DIR)
    cfg.memory.obsidian_vault = str(tmp_path / "vault")
    cfg.memory.notes_subfolder = "notes"
    cfg.memory.chroma_path = str(tmp_path / "chroma")
    cfg.memory.recall_k = 4
    return Memory(cfg)


def _make_memory_for_reconcile(tmp_path: Path) -> Memory:
    """Same as _make_memory, but strips the auto-created boilerplate
    index.md first, and stops the live Obsidian watchdog. reconcile_drift()
    would otherwise see index.md as "drifted" (never auto-indexed by
    __init__) and — since Postgres is the real, shared database, not a
    disposable per-test one — write this temp vault's generic placeholder
    text over the SAME "index.md::0" row the real vault uses, clobbering it
    if the user ever customized that note. The watchdog is stopped because
    it reacts to any .md file this test writes and calls _index_file() on
    its own background thread, independent of and racing with whatever
    reconcile_drift(dry_run=...) does — without stopping it, a dry_run test
    can observe a write that came from the watchdog, not from reconcile."""
    mem = _make_memory(tmp_path)
    (mem.vault / "index.md").unlink(missing_ok=True)
    # stop_watchdog() rather than poking _observer: it is legitimately None
    # when the OS has run out of inotify instances, which is exactly the
    # condition that stopped the whole backend from booting.
    mem.stop_watchdog()
    return mem


async def _insert_pg_row(key: str, value: str = "x"):
    from chromadb.utils import embedding_functions
    default_ef = embedding_functions.DefaultEmbeddingFunction()
    emb = list(default_ef([value])[0])
    row_id = uuid.uuid4()
    async with async_session_maker() as session:
        session.add(StructuredMemory(
            id=row_id, key=key, value=value, embedding=emb,
            status="active", approved=True,
        ))
        await session.commit()
    return row_id


async def _pg_key_exists(key: str) -> bool:
    from sqlalchemy import select
    async with async_session_maker() as session:
        res = await session.execute(select(StructuredMemory.key).where(StructuredMemory.key == key))
        return res.scalar_one_or_none() is not None


async def _delete_pg_rows(*keys: str):
    from sqlalchemy import delete
    async with async_session_maker() as session:
        await session.execute(delete(StructuredMemory).where(StructuredMemory.key.in_(keys)))
        await session.commit()


# ── _is_vault_file_key: the persona/vault namespace-collision guard ────────

def test_is_vault_file_key_accepts_vault_chunk_keys():
    assert Memory._is_vault_file_key("notes/some-note.md::0") == "notes/some-note.md"
    assert Memory._is_vault_file_key("people/bob.md::12") == "people/bob.md"


def test_is_vault_file_key_rejects_persona_learned_keys():
    # persona::learned::{uuid} must never be mistaken for a vault path, or
    # reconcile_drift would delete a durable user fact as an "orphan".
    assert Memory._is_vault_file_key(f"persona::learned::{uuid.uuid4()}") is None


def test_is_vault_file_key_rejects_keys_with_no_separator():
    assert Memory._is_vault_file_key("not-a-chunk-key") is None


# ── _pg_indexed_paths / _chroma_indexed_paths (read-only / instance-local) ─

def test_pg_indexed_paths_filters_out_persona_keys(tmp_path):
    mem = _make_memory(tmp_path)
    vault_key = f"reconcile-test-{uuid.uuid4()}/note.md::0"
    persona_key = f"persona::learned::{uuid.uuid4()}"
    try:
        run_db_sync(_insert_pg_row(vault_key))
        run_db_sync(_insert_pg_row(persona_key))

        paths = mem._pg_indexed_paths()  # read-only: safe against the real table

        assert vault_key.rsplit("::", 1)[0] in paths
        assert not any(p.startswith("persona") for p in paths)
    finally:
        run_db_sync(_delete_pg_rows(vault_key, persona_key))


def test_chroma_indexed_paths_reads_metadata_path(tmp_path):
    mem = _make_memory(tmp_path)  # own fresh temp chroma dir, never shared
    mem.col.upsert(ids=["chunk-1"], documents=["hello"], metadatas=[{"path": "notes/x.md", "chunk": 0}])

    paths = mem._chroma_indexed_paths()

    assert "notes/x.md" in paths


# ── reconcile_drift(): orchestration logic, with _pg_indexed_paths patched
# to a controlled set so the orphan-diff never touches real global rows ───

def test_reconcile_drift_reindexes_file_present_in_chroma_but_missing_from_postgres(tmp_path):
    mem = _make_memory_for_reconcile(tmp_path)
    rel = f"reconcile-test-{uuid.uuid4()}/drifted.md"
    note_path = mem.vault / rel
    note_path.parent.mkdir(parents=True, exist_ok=True)
    note_path.write_text("some real content that needs indexing", encoding="utf-8")

    # Simulate the drift: indexed in Chroma (real, isolated), absent from
    # Postgres (patched — never scan the real shared table).
    mem.col.upsert(ids=["drift-chunk-0"], documents=["some real content"],
                    metadatas=[{"path": rel, "chunk": 0}])

    try:
        with patch.object(mem, "_pg_indexed_paths", return_value=set()):
            report = mem.reconcile_drift()

        entry = next((d for d in report["drifted"] if d["path"] == rel), None)
        assert entry is not None
        assert entry["in_chroma"] is True
        assert entry["in_postgres"] is False

        # After reconciliation it should be reachable in both stores for real.
        assert rel in mem._pg_indexed_paths()
        assert rel in mem._chroma_indexed_paths()
    finally:
        mem._delete_by_rel(rel)


def test_reconcile_drift_clears_orphaned_entries_for_files_no_longer_in_vault(tmp_path):
    mem = _make_memory_for_reconcile(tmp_path)
    rel = f"reconcile-test-{uuid.uuid4()}/gone.md"
    key = f"{rel}::0"
    # A real row exists, but no matching file is in this vault at all.
    run_db_sync(_insert_pg_row(key))

    try:
        with patch.object(mem, "_pg_indexed_paths", return_value={rel}):
            report = mem.reconcile_drift()

        assert rel in report["orphaned"]
        assert report["orphans_cleared"] >= 1
        assert not run_db_sync(_pg_key_exists(key))
    finally:
        run_db_sync(_delete_pg_rows(key))


def test_reconcile_drift_never_treats_persona_keys_as_orphans(tmp_path):
    mem = _make_memory_for_reconcile(tmp_path)
    persona_key = f"persona::learned::{uuid.uuid4()}"
    run_db_sync(_insert_pg_row(persona_key, value="boss prefers dark roast coffee"))

    # Simulate exactly what the real _pg_indexed_paths() would return for a
    # global table containing this persona row plus one unrelated stray
    # file-chunk key: applying the REAL filter, the persona key never
    # survives into the returned set, so it can never be treated as an
    # orphan below — this exercises that real guarantee without scanning
    # (and risking a delete against) the actual shared table.
    fake_global_keys = [persona_key, "some-other-vault/unrelated.md::0"]
    patched_paths = {p for k in fake_global_keys if (p := Memory._is_vault_file_key(k))}

    try:
        with patch.object(mem, "_pg_indexed_paths", return_value=patched_paths):
            report = mem.reconcile_drift()

        assert persona_key not in report["orphaned"]
        assert "some-other-vault/unrelated.md" in report["orphaned"]  # the decoy IS treated as orphaned
        assert run_db_sync(_pg_key_exists(persona_key)), (
            "a persona::learned fact must survive reconcile_drift() untouched"
        )
    finally:
        run_db_sync(_delete_pg_rows(persona_key))


def test_reconcile_drift_dry_run_reports_without_writing(tmp_path):
    mem = _make_memory_for_reconcile(tmp_path)
    rel = f"reconcile-test-{uuid.uuid4()}/would-drift.md"
    note_path = mem.vault / rel
    note_path.parent.mkdir(parents=True, exist_ok=True)
    note_path.write_text("content not yet indexed anywhere", encoding="utf-8")

    with patch.object(mem, "_pg_indexed_paths", return_value=set()):
        report = mem.reconcile_drift(dry_run=True)

    entry = next((d for d in report["drifted"] if d["path"] == rel), None)
    assert entry is not None
    assert report["reindexed"] == 0
    assert report["orphans_cleared"] == 0
    # dry_run must not have actually indexed it.
    assert rel not in mem._chroma_indexed_paths()


def test_reconcile_drift_is_a_no_op_when_already_consistent(tmp_path):
    mem = _make_memory_for_reconcile(tmp_path)
    rel = f"reconcile-test-{uuid.uuid4()}/consistent.md"
    note_path = mem.vault / rel
    note_path.parent.mkdir(parents=True, exist_ok=True)
    note_path.write_text("already indexed in both stores", encoding="utf-8")
    mem._index_file(note_path)

    try:
        with patch.object(mem, "_pg_indexed_paths", return_value={rel}):
            report = mem.reconcile_drift()

        assert not any(d["path"] == rel for d in report["drifted"])
        assert rel not in report["orphaned"]
    finally:
        mem._delete_by_rel(rel)
