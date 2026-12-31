"""Long-term memory for FRIDAY — her SECOND BRAIN, built in Obsidian.

Two layers, kept in sync:
  * Obsidian vault  — a folder of human-readable, LINKED markdown notes (the source
    of truth; open it in Obsidian and watch the graph grow).
  * ChromaDB        — a vector index over those notes for semantic recall (RAG).

A real "second brain": notes are TYPED into folders (people / projects / concepts /
learned / journal / notes), carry frontmatter (type, tags, created) and [[wikilinks]]
to related notes, and there's a daily journal. `remember()` writes (or grows) a
structured linked note AND indexes it; `journal()` appends to today's daily note;
`recall()` is semantic search; `index_vault()` ingests anything you write yourself,
so your own Obsidian writing becomes part of her brain too.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import re
import threading
import time
from pathlib import Path

import chromadb
from friday_core.database import run_db_sync

# How long a path stays "recently written by us" after remember()/journal()
# calls _index_file() directly. The watchdog fires on the same underlying
# filesystem event a moment later; anything within this window is assumed to
# be the watchdog reacting to a write FRIDAY just made herself, not an
# external edit worth reacting to.
_SELF_WRITE_WINDOW_S = 3.0

# note type -> vault subfolder (the second-brain structure)
_FOLDERS = {
    "person": "people", "people": "people",
    "project": "projects", "projects": "projects",
    "concept": "concepts", "idea": "concepts", "concepts": "concepts",
    "learned": "learned",
    "event": "journal", "journal": "journal",
    "note": "notes", "": "notes",
}

_INDEX_MD = """---
type: moc
tags: [moc]
---

# 🧠 FRIDAY — Second Brain

Maps of content for everything FRIDAY knows. The folders fill in as she learns.

- **people/** — who matters to boss
- **projects/** — what he's building
- **concepts/** — ideas & knowledge
- **learned/** — things she researched on her own
- **journal/** — the daily log

> She writes here as she lives with boss. Open the graph view to watch it connect.
"""


def _chunk(text: str, size: int = 800) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, buf = [], ""
    for p in paras:
        if len(buf) + len(p) + 2 > size and buf:
            chunks.append(buf)
            buf = ""
        buf = f"{buf}\n\n{p}".strip()
    if buf:
        chunks.append(buf)
    return chunks or ([text.strip()] if text.strip() else [])


class Memory:
    def __init__(self, cfg):
        m = cfg.memory
        root = cfg._root  # type: ignore[attr-defined]

        self.vault = Path(m.obsidian_vault).expanduser()
        if not self.vault.is_absolute():
            self.vault = (root / self.vault).resolve()
        self.notes_dir = self.vault / m.notes_subfolder
        self.notes_dir.mkdir(parents=True, exist_ok=True)

        # Vault folders that must NEVER be indexed as memory. Beyond the
        # obvious machinery dirs, this excludes PROMPT TEMPLATE folders —
        # notably Obsidian Copilot's custom prompts, which are not notes about
        # the user at all but instructions addressed to an assistant.
        #
        # Retrieved memory is injected as a SYSTEM message, so an indexed
        # template is indistinguishable from a real instruction and hijacks
        # the turn. Live, "can you open youtube?" recalled four Copilot
        # templates ("IMPORTANT: If no YouTube video context is found, remind
        # the user to: 1. Open a YouTube video in Web Viewer...") and she
        # recited them back instead of opening youtube — and on the next try
        # skipped the tool call entirely. This is prompt injection via the
        # user's own note folder.
        self._skip_dirs = {
            str(d).strip().lower()
            for d in (getattr(m, "exclude_dirs", None) or
                      [".chroma", ".obsidian", ".trash", "copilot", "templates"])
            if str(d).strip()
        }

        # second-brain skeleton: typed folders + a map-of-content index
        for sub in ("people", "projects", "concepts", "learned", "journal", "notes"):
            (self.vault / sub).mkdir(parents=True, exist_ok=True)
        idx = self.vault / "index.md"
        if not idx.exists():
            idx.write_text(_INDEX_MD, encoding="utf-8")

        db_path = Path(m.chroma_path)
        if not db_path.is_absolute():
            db_path = (root / db_path).resolve()
        try:
            import onnxruntime
            onnxruntime.set_default_logger_severity(4)  # hide harmless provider noise
        except Exception:  # noqa: BLE001
            pass

        self.client = chromadb.PersistentClient(path=str(db_path))
        self.col = self.client.get_or_create_collection("friday_memory")
        self.recall_k = int(m.recall_k)
        print(f"[memory] second-brain vault={self.vault}  chroma={db_path}  items={self.col.count()}")

        # See _mark_self_write / _is_recent_self_write: the watchdog watches
        # the WHOLE vault, so every remember()/journal() write (which already
        # indexes explicitly, right there in the same call) also trips the
        # watchdog a moment later, which re-runs the same embedding + DB
        # delete/insert work again for no benefit — the watchdog's actual job
        # is catching edits made OUTSIDE FRIDAY (e.g. hand-editing a note in
        # Obsidian), not redoing what she just did herself.
        self._self_writes: dict[str, float] = {}
        self._self_writes_lock = threading.Lock()

        try:
            import asyncio
            self._main_loop = asyncio.get_running_loop()
        except RuntimeError:
            self._main_loop = None

        # Start Vault Watchdog
        self._start_watchdog()

    # ── sync database runner helper ──────────────────────────────────────────
    def _run_sync(self, coro):
        """Runs an async coroutine inside a persistent background event loop."""
        import asyncio
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        # If we are calling this from the thread of the main event loop, we cannot
        # block the main thread waiting for run_coroutine_threadsafe (that deadlocks).
        # In this case, fallback to the background loop thread.
        if self._main_loop is not None and self._main_loop.is_running() and running_loop != self._main_loop:
            future = asyncio.run_coroutine_threadsafe(coro, self._main_loop)
            return future.result()
        return run_db_sync(coro)

    # ── watchdog ─────────────────────────────────────────────────────────────
    def _start_watchdog(self):
        """Monitor Obsidian folder changes and propagate updates to PG/Chroma."""
        from watchdog.observers import Observer
        from watchdog.events import FileSystemEventHandler

        class VaultHandler(FileSystemEventHandler):
            def __init__(self, memory_instance):
                self.memory = memory_instance

            def on_modified(self, event):
                if event.is_directory or not event.src_path.endswith(".md"):
                    return
                # Same exclusion rule as indexing — via _is_indexable, or a
                # live edit to an excluded file re-indexes it straight back in.
                if not self.memory._is_indexable(Path(event.src_path)):
                    return
                if self.memory._is_recent_self_write(event.src_path):
                    return
                self.memory._index_file(Path(event.src_path))

            def on_created(self, event):
                if event.is_directory or not event.src_path.endswith(".md"):
                    return
                if not self.memory._is_indexable(Path(event.src_path)):
                    return
                if self.memory._is_recent_self_write(event.src_path):
                    return
                self.memory._index_file(Path(event.src_path))

            def on_deleted(self, event):
                if event.is_directory or not event.src_path.endswith(".md"):
                    return
                # NOT gated on _is_indexable: a file that used to be indexed
                # and is now excluded must still be removable.
                self.memory._delete_file(Path(event.src_path))

        self._handler = VaultHandler(self)
        # The watchdog is a NICETY: it catches edits made to the vault outside
        # FRIDAY. Everything it does is also done by reconcile_drift() on a
        # schedule, so losing it costs freshness, not correctness.
        #
        # It must therefore never prevent startup. It did: the OS ran out of
        # inotify instances (84 of 128 in use — every editor, indexer and
        # previous FRIDAY process holds some) and the ENTIRE BACKEND failed to
        # boot with `OSError: [Errno 28] inotify watch limit reached`. An
        # assistant that will not start because it cannot watch a folder for
        # convenience is a bad trade.
        self._observer = None
        try:
            observer = Observer()
            observer.schedule(self._handler, path=str(self.vault), recursive=True)
            observer.start()
        except OSError as exc:
            print(f"[memory] vault watchdog unavailable ({exc}); external edits "
                  f"will be picked up by reconcile instead of live. "
                  f"Raise fs.inotify.max_user_instances to restore live watching.")
        except Exception as exc:  # noqa: BLE001
            print(f"[memory] vault watchdog could not start ({exc}); "
                  f"continuing without live indexing")
        else:
            self._observer = observer
            print(f"[memory] Obsidian watchdog monitoring active on {self.vault}")

    def stop_watchdog(self) -> None:
        """Stop live vault watching, if it is running.

        Encapsulated because `_observer` is now legitimately None when the OS
        has no inotify instances left — every caller reaching in and calling
        `_observer.stop()` would otherwise need its own None check, and the
        one that did not have it broke.
        """
        observer = getattr(self, "_observer", None)
        if observer is None:
            return
        try:
            observer.stop()
            observer.join(timeout=5)
        except Exception:  # noqa: BLE001 — shutdown must not raise
            pass
        self._observer = None

    # ── self-write tracking (see __init__ for why) ──────────────────────────
    def _mark_self_write(self, path: Path) -> None:
        try:
            rel = str(path.resolve())
        except Exception:  # noqa: BLE001
            return
        now = time.monotonic()
        with self._self_writes_lock:
            # Piggyback a cheap sweep of stale entries onto every write instead
            # of running a separate cleanup thread for a handful of dict keys.
            stale = [p for p, t in self._self_writes.items() if now - t > _SELF_WRITE_WINDOW_S]
            for p in stale:
                del self._self_writes[p]
            self._self_writes[rel] = now

    def _is_recent_self_write(self, path_str: str) -> bool:
        try:
            rel = str(Path(path_str).resolve())
        except Exception:  # noqa: BLE001
            return False
        with self._self_writes_lock:
            ts = self._self_writes.get(rel)
        return ts is not None and (time.monotonic() - ts) <= _SELF_WRITE_WINDOW_S

    # ── helpers ──────────────────────────────────────────────────────────────
    def _folder(self, type_: str) -> Path:
        d = self.vault / _FOLDERS.get((type_ or "note").lower(), "notes")
        d.mkdir(parents=True, exist_ok=True)
        return d

    @staticmethod
    def _slug(s: str) -> str:
        return re.sub(r"[^a-z0-9]+", "-", (s or "note").lower()).strip("-")[:60] or "note"

    @staticmethod
    def _links_md(links) -> str:
        return "".join(f"- [[{str(l).strip().strip('[]')}]]\n" for l in (links or []) if str(l).strip())

    def _find_note(self, slug: str) -> Path | None:
        """Find an existing note with this slug ANYWHERE in the vault, so the same
        entity stays ONE growing note (not duplicated across type folders)."""
        for p in self.vault.rglob(f"{slug}.md"):
            if ".chroma" not in p.parts:
                return p
        return None

    # ── write: a structured, linked second-brain note ───────────────────────
    def remember(self, text: str, title: str | None = None, tags: list[str] | None = None,
                 type: str = "note", links: list | None = None,
                 aliases: list | None = None) -> str:
        """Create OR grow a linked note in the vault, then index it. If a note with
        the same title exists, append an update (so entity notes accumulate)."""
        stamp = _dt.datetime.now()
        title = (title or text[:48]).strip()
        existing = self._find_note(self._slug(title))   # one entity = one note, any folder
        path = existing or (self._folder(type) / f"{self._slug(title)}.md")

        if existing is not None:
            block = f"\n## update — {stamp:%Y-%m-%d %H:%M}\n\n{text.strip()}\n"
            lk = self._links_md(links)
            if lk:
                block += "\n### related\n" + lk
            with open(path, "a", encoding="utf-8") as f:
                f.write(block)
            self._mark_self_write(path)
            self._index_file(path)
            return f"updated [[{title}]] ({path.relative_to(self.vault)})"

        tags = tags or ["friday"]
        fm = [f"created: {stamp:%Y-%m-%d %H:%M}", f"type: {type}", f"tags: {tags}"]
        if aliases:
            fm.append(f"aliases: {aliases}")
        front = "---\n" + "\n".join(fm) + "\n---\n\n"
        body = f"# {title}\n\n{text.strip()}\n"
        lk = self._links_md(links)
        if lk:
            body += "\n## related\n" + lk
        path.write_text(front + body, encoding="utf-8")
        self._mark_self_write(path)
        self._index_file(path)
        return f"remembered as [[{title}]] ({path.relative_to(self.vault)})"

    # ── daily journal (the second-brain capture habit) ──────────────────────
    def journal(self, text: str, tags: list[str] | None = None) -> str:
        stamp = _dt.datetime.now()
        day = stamp.strftime("%Y-%m-%d")
        path = self.vault / "journal" / f"{day}.md"
        if not path.exists():
            path.write_text(
                f"---\ncreated: {day}\ntype: journal\ntags: {tags or ['journal']}\n---\n\n# {day}\n\n",
                encoding="utf-8")
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"- **{stamp:%H:%M}** {text.strip()}\n")
        self._mark_self_write(path)
        self._index_file(path)
        return f"logged to journal/{day}.md"

    # ── read ─────────────────────────────────────────────────────────────────
    def verify_and_promote_memory(self, memory_id, approved: bool = True) -> bool:
        """Promote a candidate memory to active, or archive/delete if rejected."""
        async def _update_db():
            from friday_core.database import async_session_maker, StructuredMemory
            from sqlalchemy import select
            import uuid
            
            uid = uuid.UUID(memory_id) if isinstance(memory_id, str) else memory_id
            async with async_session_maker() as session:
                stmt = select(StructuredMemory).where(StructuredMemory.id == uid)
                res = await session.execute(stmt)
                m = res.scalar_one_or_none()
                if m:
                    m.approved = approved
                    m.status = "active" if approved else "archived"
                    await session.commit()
                    return True
                return False
                
        try:
            return self._run_sync(_update_db())
        except Exception as e:
            print(f"[memory] failed to promote memory: {e}")
            return False

    def recall(self, query: str, k: int | None = None) -> list[str]:
        """Queries structured memories in PostgreSQL pgvector via cosine distance."""
        n = k or self.recall_k
        
        # Fall back to ChromaDB if Postgres is empty or not configured yet
        from chromadb.utils import embedding_functions
        default_ef = embedding_functions.DefaultEmbeddingFunction()
        query_vector = default_ef([query])[0]

        async def _query_db():
            from friday_core.database import async_session_maker, StructuredMemory
            from sqlalchemy import select
            async with async_session_maker() as session:
                stmt = (
                    select(StructuredMemory)
                    .where(StructuredMemory.status == "active")
                    .order_by(StructuredMemory.embedding.cosine_distance(list(query_vector)))
                    .limit(n)
                )
                res = await session.execute(stmt)
                memories = res.scalars().all()
                return [m.value for m in memories]

        try:
            hits = self._run_sync(_query_db())
            if hits:
                return hits
        except Exception as e:
            print(f"[memory] PG recall failed: {e}. Falling back to ChromaDB.")

        if self.col.count() == 0:
            return []
        res = self.col.query(query_texts=[query], n_results=min(n, self.col.count()))
        return (res.get("documents") or [[]])[0]

    def recall_text(self, query: str, k: int | None = None) -> str:
        hits = self.recall(query, k)
        return "\n---\n".join(hits) if hits else f"nothing in memory about: {query}"

    # ── indexing ───────────────────────────────────────────────────────────
    def _is_indexable(self, path: Path) -> bool:
        """One place deciding what counts as memory. This used to be an inline
        `".chroma" not in parts and ".obsidian" not in parts` repeated at every
        walk site, which is how the exclusion list and the orphan-cleanup list
        could disagree and strand indexed chunks nothing would ever remove."""
        try:
            rel_parts = path.relative_to(self.vault).parts
        except ValueError:
            return False
        return not any(part.lower() in self._skip_dirs for part in rel_parts)

    def _vault_markdown(self):
        """Every vault file that is eligible to be memory."""
        for md in self.vault.rglob("*.md"):
            if self._is_indexable(md):
                yield md

    def index_vault(self) -> int:
        n = 0
        for md in self._vault_markdown():
            n += self._index_file(md)
        print(f"[memory] indexed {n} chunks from the vault")
        return n

    def _delete_file(self, path: Path):
        """Deletes all indexed chunks associated with the file path from DB and Chroma."""
        try:
            rel = str(path.relative_to(self.vault))
        except Exception:
            return
        self._delete_by_rel(rel)
        print(f"[memory] Deindexed {rel} from vault")

    # ── drift reconciliation (Postgres pgvector <-> ChromaDB) ───────────────
    #
    # _index_file() writes to both stores in the same call, but each write is
    # wrapped in its OWN try/except — a transient failure on one side (a
    # Postgres restart mid-write, a Chroma disk hiccup) leaves that file
    # indexed in only one store, and the two silently drift apart. recall()
    # prefers Postgres and only ever falls back to Chroma when Postgres
    # returns LITERALLY NOTHING — so a Chroma-only file becomes permanently
    # unreachable the moment any other note exists in Postgres, with no
    # error, no log, nothing to notice.
    #
    # StructuredMemory.key is a SHARED namespace: vault-file chunks use
    # "{rel_path}::{chunk_index}" (e.g. "notes/some-note.md::0"), but
    # Persona.learn() ALSO writes rows there for durable user facts, keyed
    # "persona::learned::{uuid}". Confusing the two would be a real
    # correctness hazard — treating a persona fact's key as an "orphaned
    # file path" and deleting it. The vault-file check below only accepts
    # keys whose path-half ends in ".md" (real vault files always do;
    # "persona::learned" never does), so the two namespaces can never cross.

    @staticmethod
    def _is_vault_file_key(key: str) -> str | None:
        """Return the vault-relative path if `key` is a vault-file chunk key
        ("{rel}::{i}"), else None. Guards against the shared key namespace
        with Persona's "persona::learned::{uuid}" facts, which never end in
        ".md" and must never be mistaken for a vault path."""
        if "::" not in key:
            return None
        rel = key.rsplit("::", 1)[0]
        return rel if rel.endswith(".md") else None

    def _pg_indexed_paths(self) -> set[str]:
        async def _query():
            from friday_core.database import async_session_maker, StructuredMemory
            from sqlalchemy import select
            async with async_session_maker() as session:
                res = await session.execute(select(StructuredMemory.key))
                return res.scalars().all()

        try:
            keys = self._run_sync(_query())
        except Exception as e:  # noqa: BLE001
            print(f"[memory] reconcile: failed to list Postgres keys: {e}")
            return set()
        return {p for k in keys if (p := self._is_vault_file_key(k))}

    def _chroma_indexed_paths(self) -> set[str]:
        try:
            got = self.col.get(include=["metadatas"])
        except Exception as e:  # noqa: BLE001
            print(f"[memory] reconcile: failed to list Chroma paths: {e}")
            return set()
        return {
            m["path"] for m in (got.get("metadatas") or []) if m and m.get("path")
        }

    def _delete_by_rel(self, rel: str) -> None:
        """Same as _delete_file, but takes an already-known relative path
        instead of a live Path — used for orphans whose file no longer
        exists on disk, so there's nothing to call .relative_to() on."""
        async def _delete_db():
            from friday_core.database import async_session_maker, StructuredMemory
            from sqlalchemy import delete
            async with async_session_maker() as session:
                stmt = delete(StructuredMemory).where(StructuredMemory.key.like(f"{rel}::%"))
                await session.execute(stmt)
                await session.commit()

        try:
            self._run_sync(_delete_db())
        except Exception as e:  # noqa: BLE001
            print(f"[memory] reconcile: PG delete failed for {rel}: {e}")

        try:
            self.col.delete(where={"path": rel})
        except Exception as e:  # noqa: BLE001
            print(f"[memory] reconcile: Chroma delete failed for {rel}: {e}")

    def reconcile_drift(self, dry_run: bool = False) -> dict:
        """Find every vault file that isn't represented in BOTH stores, and
        re-index it (writing fresh to both) so it becomes reachable via
        recall() again regardless of which store answers. Also clears out
        entries for files that no longer exist in the vault at all (e.g. the
        vault was rsynced/moved and a note was deleted outside of FRIDAY,
        past what the live watchdog could catch).

        Safe to call repeatedly / on a schedule — an already-consistent vault
        does no writes at all. Pass dry_run=True to get the report without
        changing anything.
        """
        vault_paths: set[str] = set()
        for md in self._vault_markdown():
            try:
                vault_paths.add(str(md.relative_to(self.vault)))
            except Exception:  # noqa: BLE001
                continue

        pg_paths = self._pg_indexed_paths()
        chroma_paths = self._chroma_indexed_paths()

        drifted = []
        reindexed = 0
        for md in self._vault_markdown():
            rel = str(md.relative_to(self.vault))
            in_pg, in_chroma = rel in pg_paths, rel in chroma_paths
            if in_pg and in_chroma:
                continue
            drifted.append({"path": rel, "in_postgres": in_pg, "in_chroma": in_chroma})
            if not dry_run:
                self._index_file(md)
                reindexed += 1

        orphaned = sorted((pg_paths | chroma_paths) - vault_paths)
        orphans_cleared = 0
        if not dry_run:
            for rel in orphaned:
                self._delete_by_rel(rel)
                orphans_cleared += 1

        report = {
            "checked": len(vault_paths),
            "drifted": drifted,
            "reindexed": reindexed,
            "orphaned": orphaned,
            "orphans_cleared": orphans_cleared,
        }
        if drifted or orphaned:
            print(f"[memory] reconcile: {len(drifted)} drifted, "
                  f"{len(orphaned)} orphaned (dry_run={dry_run})")
        return report

    def _index_file(self, path: Path) -> int:
        """Chunk and index file content to both PostgreSQL (pgvector) and ChromaDB."""
        try:
            text = path.read_text(encoding="utf-8")
        except Exception:  # noqa: BLE001
            return 0
        
        # Strip frontmatter
        text = re.sub(r"(?s)^---.*?---\s*", "", text)
        rel = str(path.relative_to(self.vault))
        chunks = _chunk(text)
        if not chunks:
            return 0

        # Generate vectors using DefaultEmbeddingFunction (MiniLM-L6-v2, 384 dims)
        from chromadb.utils import embedding_functions
        default_ef = embedding_functions.DefaultEmbeddingFunction()
        embeddings = default_ef(chunks)

        # 1. Sync to PostgreSQL pgvector
        async def _sync_db():
            from friday_core.database import async_session_maker, StructuredMemory
            from sqlalchemy import delete
            async with async_session_maker() as session:
                # Delete any old chunks for this file
                stmt = delete(StructuredMemory).where(StructuredMemory.key.like(f"{rel}::%"))
                await session.execute(stmt)
                
                # Insert new chunks
                for i, (c, emb) in enumerate(zip(chunks, embeddings)):
                    m = StructuredMemory(
                        key=f"{rel}::{i}",
                        value=c,
                        embedding=list(emb),
                        status="active",
                        approved=True
                    )
                    session.add(m)
                await session.commit()

        try:
            self._run_sync(_sync_db())
        except Exception as e:
            print(f"[memory] PG sync failed for {rel}: {e}")

        # 2. Sync to ChromaDB (backwards compatibility)
        try:
            # Delete any old chunks for this file from ChromaDB first
            try:
                self.col.delete(where={"path": rel})
            except Exception:
                pass

            ids, docs, metas = [], [], []
            for i, c in enumerate(chunks):
                cid = hashlib.sha1(f"{rel}::{i}::{c}".encode()).hexdigest()
                ids.append(cid)
                docs.append(c)
                metas.append({"path": rel, "chunk": i})
            self.col.upsert(ids=ids, documents=docs, metadatas=metas)
        except Exception as e:
            print(f"[memory] Chroma upsert failed for {rel}: {e}")

        return len(chunks)
