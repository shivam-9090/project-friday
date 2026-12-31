"""FRIDAY's curiosity engine — she EXPLORES and learns on her own.

Not just "answer when asked": given a topic (physics, a math concept, a library,
anything), she researches it on the web, distills it into a clear explainer for
herself, and saves it to long-term memory (the vault → RAG), so her knowledge
genuinely grows over time and she can recall it later.

Also holds a curiosity QUEUE: things to look into later ("friday, learn about X"),
which the autonomous exploration loop drains when boss is idle.
"""
from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path

import requests


class Learner:
    def __init__(self, cfg, memory=None):
        self.host = cfg.llm.host.rstrip("/")
        self.model = cfg.llm.model
        self.keep_alive = getattr(cfg.llm, "keep_alive", -1)
        self.num_ctx = int(getattr(cfg.llm, "num_ctx", 16384))
        self.memory = memory
        root = Path(cfg._root)  # type: ignore[attr-defined]
        self.dir = (root / "../knowledge").resolve()
        self.dir.mkdir(parents=True, exist_ok=True)
        self.queue_path = self.dir / "curiosity.json"
        # queue_topic() (called live, from a turn) and next_topic() (drained by
        # the background explore loop — assistant.py's _explore_loop, its own
        # thread) can genuinely race: without a lock, two near-simultaneous
        # read-modify-writes can both read the same old list and the second
        # write clobbers the first one's addition/removal. Habits already
        # takes this precaution; the curiosity queue didn't.
        self._lock = threading.Lock()

    # ── curiosity queue ──────────────────────────────────────────────────────
    def _load_q(self) -> list:
        try:
            return json.loads(self.queue_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return []

    def _save_q(self, q: list) -> None:
        # Write-to-temp-then-rename so a crash mid-write can't truncate the
        # file (a plain write_text() can leave a half-written/corrupt file if
        # the process dies between the open and the close).
        try:
            tmp = self.queue_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(q[:50], ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.queue_path)
        except Exception:  # noqa: BLE001
            pass

    def queue_topic(self, topic: str) -> str:
        topic = (topic or "").strip()
        if not topic:
            return "give me a topic to look into."
        with self._lock:
            q = self._load_q()
            if topic.lower() not in [t.lower() for t in q]:
                q.append(topic)
                self._save_q(q)
        return f"noted — i'll read up on '{topic}' when i get a quiet moment."

    def next_topic(self) -> str | None:
        with self._lock:
            q = self._load_q()
            if not q:
                return None
            t = q.pop(0)
            self._save_q(q)
            return t

    # ── the actual learning ──────────────────────────────────────────────────
    def _llm(self, prompt: str) -> str:
        r = requests.post(
            f"{self.host}/api/chat",
            json={"model": self.model, "stream": False, "keep_alive": self.keep_alive,
                  "messages": [{"role": "user", "content": prompt}],
                  "options": {"temperature": 0.3, "num_ctx": self.num_ctx}},
            timeout=240,
        )
        r.raise_for_status()
        return (r.json()["message"].get("content") or "").strip()

    def learn(self, topic: str, log=None) -> str:
        from . import web

        def note(m):
            if log:
                try:
                    log("learn", m)
                except Exception:  # noqa: BLE001
                    pass

        topic = (topic or "").strip()
        if not topic:
            return "what should i learn about?"
        note(f"researching '{topic}'")
        try:
            digest = web.search_text(topic, max_results=6)
        except Exception as e:  # noqa: BLE001
            return f"couldn't reach the web to learn that: {e}"

        # read a couple of the top pages for depth
        pages = ""
        try:
            for r in web.search(topic, max_results=3)[:2]:
                u = r.get("href") or r.get("url")
                if u:
                    pages += "\n\n" + web.fetch_url(u, 2500)
        except Exception:  # noqa: BLE001
            pass

        explainer = self._llm(
            f"you are FRIDAY, learning '{topic}' to genuinely UNDERSTAND it and grow your own "
            f"knowledge (not just answer a question). using the web results and page text below, "
            f"write a clear, concise explainer FOR YOURSELF in markdown: the core idea/intuition, "
            f"the key points, and why it matters or how boss might use it. keep it tight (no fluff). "
            f"end with a final line exactly like 'gist: <one plain sentence>'.\n\n"
            f"=== web results ===\n{digest}\n\n=== page text ===\n{pages[:5000]}"
        )
        if not explainer:
            return f"i looked into '{topic}' but couldn't make sense of it right now."

        # save to long-term memory so it's recallable forever (RAG)
        if self.memory is not None:
            try:
                self.memory.remember(explainer, title=topic, tags=["learned"], type="learned")
            except Exception:  # noqa: BLE001
                self._save_note(topic, explainer)
        else:
            self._save_note(topic, explainer)
        note(f"learned '{topic}' and saved it")

        m = re.search(r"(?im)^gist:\s*(.+)$", explainer)
        if m:
            gist = m.group(1).strip()
        else:  # fallback: first real sentence (skip markdown headings/rules)
            gist = topic
            for ln in explainer.splitlines():
                s = ln.strip().lstrip("#").strip()
                if s and not s.startswith(("=", "-", "*", ">")) and len(s) > 15:
                    gist = s[:180]
                    break
        return f"learned about {topic} — {gist}"

    def _save_note(self, topic: str, text: str) -> None:
        slug = re.sub(r"[^a-z0-9]+", "-", topic.lower()).strip("-")[:50] or "topic"
        try:
            (self.dir / f"{slug}.md").write_text(f"# {topic}\n\n{text}\n", encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
