"""FRIDAY's autonomous coding agent.

Give it a task → it PLANS, WRITES the code files, RUNS a test/build command, reads
the error (file + line), FIXES the code, and re-tests — looping until the test is
green (or it gives up after a few tries). Exposed to the brain as the `code_task`
tool, so "write a script that …", "implement X and test it", "fix this bug" become
a real agentic build-test-fix loop instead of a single shot.

Self-contained: talks to the same Ollama model directly and runs commands itself
(in the sandbox), so it doesn't tangle with the brain's own tool loop.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import requests


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (s or "").lower()).strip("-")[:40] or "task"


def _extract_json(s: str) -> dict | None:
    s = (s or "").strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", s, re.S)
    if m:
        s = m.group(1).strip()
    i = s.find("{")
    if i < 0:
        return None
    depth = 0
    instr = esc = False
    for j in range(i, len(s)):
        c = s[j]
        if esc:
            esc = False
            continue
        if c == "\\":
            esc = True
            continue
        if c == '"':
            instr = not instr
        elif not instr:
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(s[i:j + 1])
                    except Exception:  # noqa: BLE001
                        return None
    return None


_PLAN_SYS = (
    "you are FRIDAY's autonomous coding agent on a linux pc. given a task, produce a "
    "COMPLETE, runnable solution. respond with STRICT JSON ONLY — no prose, no markdown "
    "fences: {\"plan\": str, \"files\": [{\"path\": str, \"content\": str}], \"test_cmd\": str}. "
    "rules: write real, working code; include a quick self-test or assertions so the "
    "test actually verifies CORRECTNESS; test_cmd is ONE shell command, run in the project "
    "folder, that builds/runs/tests it and EXITS 0 on success (e.g. 'python -m pytest -q' "
    "or 'python main.py'); use the system 'python' for python; paths are relative to the "
    "project folder."
)
_FIX_SYS = (
    "you are FRIDAY's coding agent. the test command FAILED. given the task, the current "
    "files, and the error output, FIX the code so the test passes. find the error (file + "
    "line) in the output and correct it. respond with STRICT JSON ONLY, same shape "
    "{\"plan\": str, \"files\": [{\"path\": str, \"content\": str}], \"test_cmd\": str}; return the "
    "FULL corrected content of every file (changed and unchanged); you may adjust test_cmd."
)


class Coder:
    def __init__(self, cfg):
        self.host = cfg.llm.host.rstrip("/")
        self.model = cfg.llm.model
        self.keep_alive = getattr(cfg.llm, "keep_alive", -1)
        self.num_ctx = int(getattr(cfg.llm, "num_ctx", 16384))
        root = Path(cfg._root)  # type: ignore[attr-defined]
        sb = getattr(getattr(cfg, "tools", None), "sandbox_dir", None) or "../sandbox"
        self.base = (Path(sb) if Path(sb).is_absolute() else (root / sb)).resolve()
        self.base.mkdir(parents=True, exist_ok=True)

    def _llm(self, system: str, user: str) -> str:
        r = requests.post(
            f"{self.host}/api/chat",
            json={"model": self.model, "stream": False, "keep_alive": self.keep_alive,
                  "messages": [{"role": "system", "content": system},
                               {"role": "user", "content": user}],
                  "options": {"temperature": 0.2, "num_ctx": self.num_ctx}},
            timeout=300,
        )
        r.raise_for_status()
        return (r.json()["message"].get("content") or "").strip()

    def _sh(self, cmd: str, cwd: Path, timeout: float = 300) -> tuple[str, int]:
        try:
            out = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                                 cwd=str(cwd), timeout=timeout)
        except subprocess.TimeoutExpired:
            return f"(timed out after {timeout:.0f}s)", 124
        except Exception as e:  # noqa: BLE001
            return f"(could not run: {e})", 1
        body = ((out.stdout or "") + (("\n" + out.stderr) if out.stderr else "")).strip()
        return body, out.returncode

    def _write(self, proj: Path, files: list) -> list[str]:
        written = []
        for f in files or []:
            rel = str(f.get("path", "")).strip().lstrip("/\\")
            if not rel:
                continue
            p = (proj / rel).resolve()
            if proj != p and proj not in p.parents:   # never escape the project dir
                continue
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(f.get("content", ""), encoding="utf-8")
            written.append(rel)
        return written

    @staticmethod
    def _render(files: list) -> str:
        return "\n\n".join(f"--- {f.get('path')} ---\n{str(f.get('content',''))[:2500]}"
                           for f in (files or []))

    # Recognized ways to say "I mean FRIDAY's own codebase" when asking for a
    # code_task. Anything else — including no project at all, the common case
    # for a casual "write me a quick script" request — gets a plain scratch
    # directory instead. This used to be inverted: ANY code_task with no
    # project created a real branch + git worktree inside the FRIDAY repo
    # itself, so every one-off scripting favor left a stray "task-<slug>"
    # branch behind — conflating "autonomous work on my own source" (where a
    # reviewable branch is the whole point) with "help me write an unrelated
    # script" (which has nothing to do with this repo and shouldn't touch its
    # git history at all).
    _SELF_REPO_ALIASES = frozenset({"friday", "baymax", "project-friday", "self", "this project"})

    def run(self, task: str, project: str = "", max_iters: int = 5, log=None) -> str:
        def note(m):
            if log:
                try:
                    log("coder", m)
                except Exception:  # noqa: BLE001
                    pass

        root_dir = Path(__file__).resolve().parent.parent.parent
        wants_self_repo = project.strip().lower() in self._SELF_REPO_ALIASES
        is_git = wants_self_repo and (root_dir / ".git").exists()

        proj = Path(project) if project and Path(project).is_absolute() else (self.base / (_slug(project or task)))

        if is_git:
            branch_name = f"task-{_slug(project or task)}"
            note(f"Creating git worktree branch '{branch_name}' at {proj}")
            subprocess.run("git worktree prune", shell=True, cwd=str(root_dir))
            
            if proj.exists():
                import shutil
                try:
                    shutil.rmtree(proj)
                except Exception:
                    pass
            
            check_branch = subprocess.run(f"git rev-parse --verify {branch_name}", shell=True, cwd=str(root_dir), capture_output=True)
            if check_branch.returncode == 0:
                subprocess.run(f"git branch -D {branch_name}", shell=True, cwd=str(root_dir))
                
            cmd = f"git worktree add -b {branch_name} {str(proj)}"
            out, code = self._sh(cmd, root_dir)
            if code != 0:
                note(f"Failed to create git worktree: {out}. Falling back to plain directory.")
                proj.mkdir(parents=True, exist_ok=True)
        else:
            proj.mkdir(parents=True, exist_ok=True)

        note(f"task → {proj}")

        spec = _extract_json(self._llm(_PLAN_SYS, f"task:\n{task}"))
        if not spec or not spec.get("files"):
            return "i couldn't turn that into a concrete code plan — can you give a bit more detail?"

        last_err = ""
        for it in range(1, max_iters + 1):
            written = self._write(proj, spec.get("files", []))
            note(f"iter {it}: wrote {written}")
            test = (spec.get("test_cmd") or "").strip()
            if not test:
                return f"wrote the code to {proj} ({', '.join(written)}) — no test step was produced."
            out, code = self._sh(test, proj)
            note(f"iter {it}: `{test}` → exit {code}")
            if code == 0:
                diff_text = ""
                if is_git:
                    diff_res, _ = self._sh("git diff", proj)
                    if diff_res:
                        diff_text = f"\n\n### Git Changes:\n```diff\n{diff_res[:1000]}\n```"
                return (f"done — it works. wrote it to {proj} ({', '.join(written)}); "
                        f"`{test}` passed on iteration {it}.{diff_text}")
            last_err = out
            if it < max_iters:
                fixed = _extract_json(self._llm(
                    _FIX_SYS,
                    f"task:\n{task}\n\ncurrent files:\n{self._render(spec.get('files', []))}\n\n"
                    f"test_cmd: {test}\n\nerror output:\n{out[:3000]}"))
                if not fixed or not fixed.get("files"):
                    break
                spec = fixed

        diff_text = ""
        if is_git:
            diff_res, _ = self._sh("git diff", proj)
            if diff_res:
                diff_text = f"\n\n### Git Changes:\n```diff\n{diff_res[:1000]}\n```"
        return (f"i got it most of the way but couldn't get the test green after {max_iters} tries. "
                f"code is in {proj}. last error:\n{last_err[:600]}{diff_text}")
