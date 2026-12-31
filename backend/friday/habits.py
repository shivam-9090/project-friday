"""Habits — pattern & tool-sequence learning across differently-worded requests.

This is the difference between "remembering facts" (persona.py, memory.py) and
actually LEARNING FROM DOING: every time FRIDAY finishes a turn that used tools,
she checks whether this request is semantically the SAME task as one she's
solved before — even if boss phrased it completely differently ("check my
inbox" vs "go through my email" vs "open my email"). If it is, she bumps a hit
counter and refreshes the stored tool sequence; if a task recurs, the NEXT time
it comes up (in yet another phrasing) she gets handed exactly what worked last
time as a hint, so she can act directly and fast instead of re-exploring the
same tools from scratch every single time.

Storage: a dedicated ChromaDB collection (same engine as memory.py's vault
index, different collection so the two never mix) — one row per DISTINCT
recognized task. `hits` counts recurrences regardless of wording; `trace` is
the most recent tool sequence that worked.

Distance threshold: empirically measured against chromadb's default embedder
(all-MiniLM-L6-v2, squared-L2 on normalized vectors) — real paraphrases of the
same request land around 0.5-1.1 distance ("check my inbox" vs "open my email"
= 0.95; "get my day started" vs "set up my workspace" = 1.10), unrelated
requests land at 1.4+ ("build me a react app" vs "set up my workspace" = 1.65).
1.15 sits just above the loosest real paraphrase and below the closest
unrelated pair.
"""
from __future__ import annotations

import re
import datetime as _dt
import hashlib
import threading
import onnxruntime
from pathlib import Path

import chromadb


class Habits:
    MATCH_DISTANCE = 1.15    # see module docstring — tuned against real chroma distances
    MIN_HITS_FOR_HINT = 2    # only hint once a pattern has recurred at least once

    def __init__(self, cfg):
        root = cfg._root  # type: ignore[attr-defined]  # = backend/
        m = getattr(cfg, "memory", None)
        chroma_dir = getattr(m, "chroma_path", None) if m else None
        db_path = Path(chroma_dir) if chroma_dir else Path("../workspace/.chroma_habits")
        if not db_path.is_absolute():
            db_path = (root / db_path).resolve()
        db_path.mkdir(parents=True, exist_ok=True)
        try:
            onnxruntime.set_default_logger_severity(4)  # hide harmless provider noise
        except Exception:  # noqa: BLE001
            pass
        self.client = chromadb.PersistentClient(path=str(db_path))
        self.col = self.client.get_or_create_collection("friday_habits")
        self._lock = threading.Lock()
        self._last_habit_id = None
        print(f"[habits] pattern memory at {db_path}  patterns={self.col.count()}")

    @staticmethod
    def _trace_text(trace: list[dict]) -> str:
        return "\n".join(
            f"- {t.get('name')}({str(t.get('args'))[:160]}) -> {str(t.get('result'))[:160]}"
            for t in trace)

    @staticmethod
    def _is_trace_successful(trace: list[dict]) -> bool:
        # String results are judged the same way Brain judges a tool error
        # mid-turn (see Brain._looks_like_tool_error) — anchored to how a
        # failure actually STARTS ("Error: ...", "shell error: ...", etc.),
        # not a bare substring search. This used to be `"error" in res_lower`,
        # which flags a perfectly successful web_search result titled "10
        # common errors in python" as a failure — so that turn's tool
        # sequence would never get marked verified, and a genuinely useful
        # habit would silently never become a hint.
        from .brain import Brain

        for t in trace:
            res = t.get("result")
            if not res:
                return False
            if isinstance(res, str):
                if Brain._looks_like_tool_error(res):
                    return False
            elif isinstance(res, dict):
                if res.get("exit_code", 0) != 0:
                    return False
                if res.get("success") is False:
                    return False
                # dict-shaped tool results (e.g. structured MCP output) don't
                # go through _looks_like_tool_error's string-anchored check,
                # but an explicit error/exception KEY is an unambiguous signal
                # either way, so that check stays.
                if "error" in res or "exception" in res:
                    return False
        return True

    @staticmethod
    def _is_correction(text: str) -> bool:
        text_clean = re.sub(r"[^\w\s]", "", text.lower().strip())
        corrections = {
            "no", "wrong", "undo", "incorrect", "stop", "cancel", "no that is wrong",
            "that is wrong", "undo that", "dont do that", "that failed", "did not work",
            "didnt work", "not working"
        }
        for word in corrections:
            if text_clean == word or text_clean.startswith(word + " "):
                return True
        return False

    def demote_last_habit(self) -> None:
        if not self._last_habit_id:
            return
        with self._lock:
            try:
                res = self.col.get(ids=[self._last_habit_id], include=["metadatas"])
                metas = res.get("metadatas")
                if metas and metas[0]:
                    meta = metas[0]
                    hits = int(meta.get("hits", 1)) - 2
                    if hits <= 0:
                        self.col.delete(ids=[self._last_habit_id])
                        print(f"[habits] Deleted corrected/demoted candidate habit: {self._last_habit_id}")
                    else:
                        self.col.update(
                            ids=[self._last_habit_id],
                            metadatas=[{"trace": meta.get("trace", ""), "hits": hits, "verified": 0, "last_ts": meta.get("last_ts", "")}]
                        )
                        print(f"[habits] Demoted habit {self._last_habit_id} to hits={hits} and verified=0")
            except Exception as e:
                print(f"[habits] Failed to demote habit: {e}")
            finally:
                self._last_habit_id = None

    # ── recognize: is this request one we've solved before? ──────────────────
    def hint(self, user_text: str) -> str | None:
        """If this request matches a previously-solved pattern, return a system
        note describing exactly what worked last time — so the brain can act
        directly instead of re-exploring. None if there's no confident match."""
        if not user_text:
            return None

        # 1. Intercept negative corrections to demote/delete the last run habit
        if self._is_correction(user_text) and self._last_habit_id:
            self.demote_last_habit()
            return None

        # 2. Reset last_habit_id so we do not demote on subsequent unrelated turns
        self._last_habit_id = None

        if self.col.count() == 0:
            return None

        try:
            res = self.col.query(query_texts=[user_text], n_results=1,
                                 include=["metadatas", "documents", "distances"])
        except Exception:  # noqa: BLE001
            return None
        dists = (res.get("distances") or [[]])[0]
        if not dists or dists[0] > self.MATCH_DISTANCE:
            return None
        meta = (res.get("metadatas") or [[{}]])[0][0]
        hits = int(meta.get("hits", 1))

        # 3. Only suggest hints if the habit is verified
        if int(meta.get("verified", 0)) != 1:
            return None

        if hits < self.MIN_HITS_FOR_HINT:
            return None
        trace = meta.get("trace", "")
        if not trace:
            return None
        last_phrase = (res.get("documents") or [[""]])[0][0]
        return (
            f"(pattern recognized: this looks like a task you've handled {hits} times before "
            f"— most recently phrased as \"{last_phrase[:100]}\". last time this exact sequence "
            f"of tool calls worked; if this is really the same task, act on it directly and "
            f"confidently instead of re-exploring from scratch:\n{trace[:900]})"
        )

    # ── record: learn from what just happened ─────────────────────────────
    def observe(self, user_text: str, trace: list[dict], reply: str) -> None:
        """Call after a turn completes. Folds this exchange into the matching
        pattern (bumping its hit count, keeping the freshest phrasing + trace)
        or starts a new one. Tool-less turns aren't worth tracking — there's no
        sequence to accelerate."""
        if not user_text or not trace:
            return
        trace_txt = self._trace_text(trace)
        verified_status = 1 if self._is_trace_successful(trace) else 0
        now = _dt.datetime.now().isoformat(timespec="seconds")

        with self._lock:
            match_id, meta = None, {}
            if self.col.count() > 0:
                try:
                    res = self.col.query(query_texts=[user_text], n_results=1,
                                         include=["metadatas", "distances"])
                    dists = (res.get("distances") or [[]])[0]
                    if dists and dists[0] <= self.MATCH_DISTANCE:
                        match_id = (res.get("ids") or [[None]])[0][0]
                        meta = (res.get("metadatas") or [[{}]])[0][0]
                except Exception:  # noqa: BLE001
                    match_id = None
            if match_id:
                hits = int(meta.get("hits", 1)) + 1
                self.col.update(
                    ids=[match_id],
                    documents=[user_text],   # keep the MOST RECENT phrasing (style drifts)
                    metadatas=[{"trace": trace_txt, "hits": hits, "verified": verified_status, "last_ts": now,
                               "first_ts": meta.get("first_ts", now)}],
                )
                self._last_habit_id = match_id
            else:
                cid = hashlib.sha1(f"{user_text}::{now}".encode()).hexdigest()
                self.col.add(
                    ids=[cid], documents=[user_text],
                    metadatas=[{"trace": trace_txt, "hits": 1, "verified": verified_status, "last_ts": now, "first_ts": now}],
                )
                self._last_habit_id = cid

    # ── daily digest: what recurred today (for the night report / growth) ────
    def digest(self, top: int = 5, since_today: bool = True) -> str:
        if self.col.count() == 0:
            return "no patterns learned yet."
        try:
            all_ = self.col.get(include=["metadatas", "documents"])
        except Exception:  # noqa: BLE001
            return "no patterns learned yet."
        rows = list(zip(all_.get("documents", []), all_.get("metadatas", [])))
        if since_today:
            today = _dt.date.today().isoformat()
            rows = [(d, m) for d, m in rows if str(m.get("last_ts", "")).startswith(today)]
        rows.sort(key=lambda dm: int(dm[1].get("hits", 1)), reverse=True)
        if not rows:
            return "no recurring patterns today."
        lines = [f"- \"{d[:70]}\" (seen {m.get('hits')}x total)" for d, m in rows[:top]]
        return "recognized recurring patterns:\n" + "\n".join(lines)
