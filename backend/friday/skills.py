"""Skills — teachable how-tos FRIDAY learns and follows.

Each skill is a markdown file in skills/ :

    # <name>
    > one-line description of WHEN to use it
    <the step-by-step how-to / commands / reference>

Every turn FRIDAY sees a short INDEX (name + description) of all skills, and pulls
the full how-to with `use_skill` when one is relevant. `learn_skill` writes a new
one, so boss — or FRIDAY herself, after figuring something out — can teach her
tricks that STICK across sessions (real learning, not just this conversation).
"""
from __future__ import annotations

import re
from pathlib import Path


class Skills:
    def __init__(self, cfg):
        root = Path(cfg._root)  # type: ignore[attr-defined]  # backend/
        d = getattr(getattr(cfg, "skills", None), "dir", None) or "../skills"
        self.dir = Path(d) if Path(d).is_absolute() else (root / d).resolve()
        self.dir.mkdir(parents=True, exist_ok=True)
        # index() runs on EVERY turn (it's injected into the system prompt) and
        # self_improve auto-learns new skills over time, so this list only
        # grows. Without caching, a turn pays a glob() + full read+parse of
        # every skill file just to rebuild an index that's usually unchanged
        # since the last turn. Cache it, keyed on a cheap (name, mtime) stat
        # signature per file — a stat() is far cheaper than open+read+parse,
        # and it also catches a skill being hand-edited in place, not just
        # added/removed.
        self._index_cache: str | None = None
        self._index_sig: tuple | None = None

    @staticmethod
    def _slug(name: str) -> str:
        return re.sub(r"[^a-z0-9]+", "-", (name or "").strip().lower()).strip("-") or "skill"

    @staticmethod
    def _desc(text: str) -> str:
        for ln in text.splitlines():
            s = ln.strip()
            if s.startswith(">"):
                return s.lstrip("> ").strip()
        for ln in text.splitlines():           # fallback: first real line
            s = ln.strip()
            if s and not s.startswith("#"):
                return s[:120]
        return ""

    def _items(self) -> list[tuple[str, str]]:
        out = []
        for f in sorted(self.dir.glob("*.md")):
            try:
                out.append((f.stem, self._desc(f.read_text(encoding="utf-8"))))
            except Exception:  # noqa: BLE001
                pass
        return out

    def _current_sig(self) -> tuple:
        """Cheap signature of the skills dir: stat() every file, don't read any."""
        try:
            return tuple(sorted(
                (f.name, f.stat().st_mtime_ns) for f in self.dir.glob("*.md")
            ))
        except Exception:  # noqa: BLE001
            return ()

    def index(self) -> str:
        """Short index injected into FRIDAY's context every turn.

        Rebuilt only when the skills directory actually changed since the
        last call — stat()-cheap to check, so an unchanged skill set (the
        common case, every turn) costs a directory listing + a handful of
        stat() calls instead of opening and parsing every skill file.
        """
        sig = self._current_sig()
        if sig == self._index_sig and self._index_cache is not None:
            return self._index_cache

        items = self._items()
        result = "" if not items else (
            "skills you've learned (call use_skill with the name to read the full "
            "how-to BEFORE doing one of these):\n"
            + "\n".join(f"- {n}: {d}" for n, d in items)
        )
        self._index_sig = sig
        self._index_cache = result
        return result

    def list_text(self) -> str:
        items = self._items()
        if not items:
            return "no skills learned yet. teach me one with learn_skill."
        return "\n".join(f"- {n}: {d}" for n, d in items)

    def get(self, name: str) -> str:
        slug = self._slug(name)
        f = self.dir / f"{slug}.md"
        if not f.exists():
            for g in self.dir.glob("*.md"):     # fuzzy match
                if slug in g.stem or g.stem in slug:
                    f = g
                    break
        if not f.exists():
            have = ", ".join(n for n, _ in self._items()) or "none"
            return f"no skill named '{name}'. skills i have: {have}."
        try:
            return f.read_text(encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            return f"couldn't read skill '{name}': {e}"

    def add(self, name: str, steps: str, description: str = "") -> str:
        slug = self._slug(name)
        body = f"# {name.strip()}\n"
        if description.strip():
            body += f"> {description.strip()}\n"
        body += "\n" + (steps or "").strip() + "\n"
        try:
            (self.dir / f"{slug}.md").write_text(body, encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            return f"couldn't save skill: {e}"
        return f"got it — learned '{slug}'. i'll remember how to do that."
