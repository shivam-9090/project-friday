"""Tools FRIDAY can call. Exposed to gpt-oss:20b as JSON function schemas.

Each tool is (schema, fn). fn takes kwargs, returns a short string FRIDAY can
read back. Keep returns concise — they get spoken.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import re
import subprocess
import threading
from collections.abc import Callable
from pathlib import Path

from friday.launch import launch_and_verify, open_in_browser

from friday_core.kernel.schema_policy import (
    ArgumentSchemaPolicyError,
    normalize_argument_schema,
)


def _safe_path_str(value, default: str | None = None) -> str | None:
    """Return `value` if it is a real path-like string, else `default`.

    Config values (or, in tests, an unconfigured MagicMock attribute) sometimes
    aren't a string at all. `unittest.mock.MagicMock` implements `__fspath__`,
    so an unconfigured mock attribute doesn't raise when handed to os.makedirs /
    Path() — it silently stringifies into something like
    'MagicMock/mock.tools.sandbox_dir/139...' and that gets created as a real
    directory in the current working directory. Validate before treating
    anything as a filesystem path so a bad config value fails safe instead of
    littering disk with garbage-named directories.
    """
    if isinstance(value, (str, Path)) and str(value).strip():
        return str(value)
    return default


class ToolRegistry:
    def __init__(self, cfg, memory=None, mcp=None, persona=None, vision=None, chief=None,
                 phone=None, skills=None, coder=None, reflect_fn=None, learner=None, habits=None):
        self.cfg = cfg
        # Long tools detach and report back (P1.4.5). Owned HERE, by the one
        # object every tool call already goes through, so there is exactly one
        # runner per registry — a second one somewhere else would report the
        # results of missions nobody is holding.
        try:
            from friday_core.realtime.missions import from_config as _missions_cfg

            self.missions = _missions_cfg(cfg)
        except Exception:  # noqa: BLE001 — never block startup
            self.missions = None
        self.memory = memory
        # Set by the orchestrator once the brain exists (see its __init__).
        # `recall` searches the vault — notes someone wrote once. Nothing
        # could search the CONVERSATION, so when boss said "check your
        # memory" she invented get_system_memory, then a tool called
        # `assistant`, then told him she could not do it.
        self.brain = None
        self.mcp = mcp
        self.persona = persona
        self.vision = vision
        self.chief = chief
        self.phone = phone
        self.skills = skills
        self.coder = coder
        self.reflect_fn = reflect_fn
        self.learner = learner
        self.habits = habits
        self._registry_lock = threading.RLock()
        self._schema_change_callbacks: list[Callable[[], None]] = []
        self._schema_rejections: dict[str, str] = {}
        self._tools: dict[str, tuple[dict, Callable]] = {}
        self._mcp_map: dict[str, tuple[str, str]] = {}  # exposed name -> (server, tool)
        # ── Tool-payload budget ──────────────────────────────────────────────
        # EVERY model request re-sends every tool schema, so the tool list is a
        # fixed prefill tax on each turn's time-to-first-word. Measured on this
        # box: 11 tools -> first word at 0.43s, 61 tools -> 0.50-0.68s, with 124
        # MCP tools live. Long MCP descriptions dominate that payload, so they
        # are truncated rather than tools being dropped — capability is kept,
        # only the verbosity is trimmed. exclude_tools drops whole tools by glob
        # for anything genuinely not wanted in a voice turn.
        _mcpcfg = getattr(cfg, "mcp", None)
        self._mcp_desc_limit = int(getattr(_mcpcfg, "max_description_chars", 240) or 0)
        self._mcp_exclude = [
            str(p).strip().lower()
            for p in (getattr(_mcpcfg, "exclude_tools", None) or [])
            if str(p).strip()
        ]
        self._audit_dir_ready = False   # set True once logs/ is confirmed to exist
        self._audit_log_path: Path | None = None
        # persistent shell session: a working dir that survives across run_shell calls
        # (so `cd project` then `npm install` works like a real terminal). full access;
        # the sandbox dir is just the DEFAULT starting point, not a jail.
        sb = _safe_path_str(getattr(getattr(cfg, "tools", None), "sandbox_dir", None))
        try:
            self._shell_cwd = os.path.abspath(os.path.expanduser(sb)) if sb else os.getcwd()
            os.makedirs(self._shell_cwd, exist_ok=True)
        except Exception:  # noqa: BLE001
            self._shell_cwd = os.getcwd()
        self._bg_procs: list = []   # background processes she started
        # The most recent R2/R3 tool call blocked pending verbal confirmation
        # (name + args only, no confirmation_id — the voice-confirm path
        # below never needs one, see is_user_confirming). Brain checks this
        # at the START of the NEXT turn so a plain "yes, do it" deterministically
        # retries the SAME call, instead of depending on the model correctly
        # remembering to re-invoke the tool itself — that turned out to be
        # unreliable in practice: the model would go conversationally silent
        # instead of retrying, and the user got a generic "didn't quite land
        # that one" instead of the action ever actually happening.
        self.last_blocked_call: dict | None = None
        self._register_defaults()
        self._register_mcp()

    # ── public API ────────────────────────────────────────────────────────
    def schemas(self) -> list[dict]:
        with self._registry_lock:
            builtin = [schema for schema, _ in self._tools.values()]
            mcp = [
                _schema_raw(name, self._mcp_meta[name]["description"], self._mcp_meta[name]["schema"])
                # sorted: servers connect in any order, and a prompt that starts
                # the same way every time is what lets ollama reuse its cache
                for name in sorted(self._mcp_map)
            ]
            return builtin + mcp

    def schema_rejections(self) -> dict[str, str]:
        """Return the current provider schemas excluded by registration policy."""
        with self._registry_lock:
            return dict(self._schema_rejections)

    def add_schema_change_callback(self, callback) -> None:
        """Subscribe to atomically published dynamic schema generations."""
        with self._registry_lock:
            if callback not in self._schema_change_callbacks:
                self._schema_change_callbacks.append(callback)

    def get_risk_level(self, name: str) -> str:
        """Determines the risk classification (R0-R3) of the tool.

        R2 means "ask the user out loud, every single time". That is the right
        bar for something with a real-world side effect that is awkward or
        impossible to take back — placing a call, sending a text, uninstalling
        an app. It is the WRONG bar for launching something the user just
        asked for out loud.

        Live, "can you start the song?" called open_app(spotify) and was
        blocked pending confirmation, as was every "open youtube". Nothing
        ever launched, which read as "none of the tools work at all" — and
        because a gated call returns an error string, the model would then
        answer with an unrelated non-sequitur ("what's on your plate today,
        boss?") instead of the thing that was asked for.

        Opening an app or a URL is local, reversible, immediately visible, and
        was explicitly requested. Confirming it every time buys no safety and
        costs the assistant its usefulness.
        """
        # Destructive or full system access tools
        if name in ("run_shell", "phone_uninstall"):
            return "R3"
        # Real-world side effects that reach OTHER PEOPLE, cost money, or are
        # embarrassing to get wrong — these keep the verbal-confirmation gate.
        # code_task belongs here too: it runs commands the model wrote.
        if name in ("phone_call", "phone_text", "code_task"):
            return "R2"
        # Launches: local/phone app + URL opening, and playing a video. Visible
        # and reversible, so R1 (audited, but no confirmation prompt).
        if name in ("open_url", "open_app", "youtube_play",
                    "phone_open_app", "phone_open_url"):
            return "R1"
        # Local workspace/notes edits or preferences modifications
        if name in ("take_note", "save_document", "add_goal", "set_goal_progress", "add_task", "complete_task", 
                   "start_focus", "stop_focus", "set_reminder", "cancel_reminder", "nap_mode", "notify_phone", 
                   "remember", "journal", "learn_about", "remember_to_learn", "update_soul"):
            return "R1"
        if name in self._mcp_map:
            return self._mcp_risk(*self._mcp_map[name])
        # Safe read-only operations
        return "R0"

    #: Words in an add-on tool's name that mean it only looks.
    _MCP_READS = frozenset({
        "read", "get", "list", "search", "find", "fetch", "query", "describe", "show",
        "view", "status", "log", "logs", "diff", "blame", "info", "inspect", "resolve",
        "directory", "tree", "sequentialthinking", "snapshot", "screenshot", "console", "network", "wait",
        "time", "convert", "weather", "forecast", "recap",
    })
    #: ...and words that mean it changes something, whatever else is in the name.
    _MCP_WRITES = frozenset({
        "write", "edit", "create", "delete", "remove", "move", "rename", "update", "set",
        "add", "append", "put", "upload", "drop", "clear", "reset", "commit", "push",
        "merge", "fork", "checkout", "branch", "run", "exec", "execute", "evaluate",
        "code", "unsafe", "start", "stop", "restart", "kill", "recreate", "build", "pull",
        "install", "send", "post", "publish", "deploy", "submit", "assign",
    })
    #: Add-ons that can only touch FRIDAY's own data, so writing there is routine.
    _MCP_OWN_DATA = frozenset({"friday-workspace", "memory-graph", "sqlite"})

    def _mcp_risk(self, server: str, tool: str) -> str:
        """Risk of a tool that came from an add-on (MCP) server.

        These used to fall through to R0, so overwriting a file, running code in
        the browser or removing a container all went ahead without a question.
        The server is not asked how dangerous it is: that would let any add-on
        wave itself through. Its tool names decide, and an unclear name asks.
        """
        name = re.sub(r"([a-z])([A-Z])", r"\1_\2", tool).lower().replace("pull_request", "pr")
        words = set(re.findall(r"[a-z]+", name))
        writes = bool(words & self._MCP_WRITES)
        if server in self._MCP_OWN_DATA:
            return "R1" if writes or not words & self._MCP_READS else "R0"
        if writes:
            return "R2"
        if words & self._MCP_READS:
            return "R0"
        # Clicking and typing in the add-on's own, signed-out browser is what
        # browsing is. Asking before every click would make it useless.
        return "R1" if server == "browser" else "R2"

    def is_user_confirming(self, user_text: str) -> bool:
        """Whether the user just gave verbal consent for an R2 action.

        Delegates to the kernel policy engine so the legacy and kernel paths
        can never disagree about what counts as a "yes".
        """
        from friday_core.kernel.policy import user_is_confirming
        return user_is_confirming(user_text)

    #: Shell commands that only READ. First token only, and only when the
    #: command contains no shell metacharacter at all — see `_shell_is_read_only`.
    _READ_ONLY_SHELL = frozenset({
        "ls", "pwd", "cat", "head", "tail", "wc", "stat", "file", "du", "df",
        "free", "uptime", "whoami", "id", "date", "uname", "hostname", "env",
        "printenv", "which", "type", "ps", "top", "nproc", "lscpu", "lsblk",
        "nvidia-smi", "git", "docker", "systemctl", "journalctl", "tree",
        "find", "grep", "rg", "diff", "md5sum", "sha256sum", "readlink",
    })

    #: Subcommands that make an otherwise-reading tool write. `git status` is a
    #: read; `git push` is not, and they share a binary.
    _WRITING_SUBCOMMANDS = frozenset({
        "push", "commit", "merge", "rebase", "reset", "clean", "rm", "mv",
        "checkout", "restart", "stop", "start", "kill", "run", "exec", "prune",
        "delete", "disable", "enable", "mask", "apply", "install", "pull",
    })

    #: Anything that can chain, redirect, substitute or expand. Present at all
    #: and the command is not read-only, whatever it starts with — `ls; rm -rf
    #: /` starts with `ls`.
    _SHELL_METACHARACTERS = frozenset(";|&><`$(){}\n")

    @classmethod
    def _shell_is_read_only(cls, args: dict) -> bool:
        """Whether this shell invocation only observes.

        Deliberately strict and easy to audit. The gate exists to stop
        destructive operations, and every clever exception is a way past it,
        so anything that is not obviously a read is treated as not one.
        """
        raw = (args or {}).get("command") or (args or {}).get("cmd") or ""
        if isinstance(raw, (list, tuple)):
            # ["bash", "-lc", "ls -la"] — judge what the shell would run, not
            # the fact that it is being run through a shell.
            parts = [str(p) for p in raw]
            if parts and parts[0] in ("bash", "sh", "zsh", "/bin/bash", "/bin/sh"):
                raw = parts[-1] if len(parts) > 1 else ""
            else:
                raw = " ".join(parts)
        text = str(raw).strip()
        if not text:
            return False
        if any(ch in text for ch in cls._SHELL_METACHARACTERS):
            return False

        tokens = text.split()
        first = tokens[0].rsplit("/", 1)[-1]
        if first not in cls._READ_ONLY_SHELL:
            return False
        # `git status` reads, `git push` does not, and they share a binary.
        for token in tokens[1:]:
            if token.startswith("-"):
                continue
            return token not in cls._WRITING_SUBCOMMANDS
        return True

    def _unknown_tool(self, name: str) -> str:
        """Say what she could have called instead.

        Measured: asked "what's in the current folder", the model invoked
        `filesystem_ls`, which does not exist — the filesystem MCP server
        registers a differently-named tool. The bare reply "unknown tool:
        filesystem_ls" gave it nothing to recover with, and it answered "hey
        boss. what's up today?" — a complete non-sequitur to a simple
        question, which is exactly what "the tools don't work and she ignores
        me" looks like from the outside.

        A hallucinated tool name is nearly always a near-miss of a real one.
        Naming the closest matches turns a dead end into a retry.
        """
        import difflib

        with self._registry_lock:
            available = sorted(set(self._tools) | set(self._mcp_map))
        # 0.55, measured. A real near-miss scores well above it — "get_tasks"
        # against "list_tasks" is 0.63, "run_shell_cmd" against "run_shell"
        # 0.82 — while a wholly invented name like "frobnicate_the_thing"
        # scores 0.45 against the nearest unrelated tool. Suggesting nonsense
        # confidently is worse than suggesting nothing.
        close = difflib.get_close_matches(name, available, n=5, cutoff=0.55)
        if not close:
            # No near-match. Say so plainly rather than listing a hundred
            # tools, which is a wall the model will not read.
            return (f"error: there is no tool called {name!r}. tell boss what "
                    f"you were trying to do instead of answering something "
                    f"else.")
        return (f"error: there is no tool called {name!r}. did you mean "
                f"{', '.join(repr(c) for c in close)}? call one of those, or "
                f"tell boss you could not do it — do not answer with "
                f"something unrelated.")

    def _run_maybe_detached(self, name: str, invoke) -> str:
        """Run a tool, detaching it if it turns out to be slow (P1.4.5).

        Returns either the tool's result or an acknowledgement. The
        acknowledgement is what the MODEL sees, so it can say "running it, we
        can keep talking" instead of narrating a wait that is not happening;
        the real result arrives later through the mission runner's report
        queue and is spoken between turns.

        Falls back to a plain inline call whenever no runner is installed —
        the API process and every test harness build a registry without one,
        and a tool that refuses to run because a scheduler is missing would be
        a far worse bug than a tool that blocks.
        """
        runner = getattr(self, "missions", None)
        if runner is None:
            return invoke()

        from friday_core.realtime.missions import (ToolClass, acknowledgement,
                                                   classify_tool)

        deadline = None
        if classify_tool(name) is ToolClass.MISSION:
            # Predicted long. Give it a token wait anyway: a "mission" that
            # finishes in 300ms should still be answered in the turn rather
            # than reported back as an aside, which would be strange.
            deadline = min(runner.deadline, 0.75)

        result, mission = runner.run(name, invoke, deadline=deadline)
        if mission is None:
            return result
        return acknowledgement(name)

    def call(self, name: str, args: dict) -> str:
        # Enforce deterministic security policies
        risk = self.get_risk_level(name)

        # A shell command that only READS is not a high-risk system operation.
        # Measured: 3 of 12 ordinary questions ("is docker running", "how much
        # disk space is left", "what's in the current folder") became
        # confirmation prompts, because run_shell is R3 whatever it runs. That
        # is the same over-gating get_risk_level already documents for
        # open_app — confirming a read every time buys no safety and costs the
        # assistant its usefulness.
        if name == "run_shell" and self._shell_is_read_only(args):
            risk = "R1"

        # Where she is changes what she may do (P3.3.3, §9). Deliberately
        # expressed as a RISK LEVEL rather than as a second gate: the R2/R3
        # machinery below already asks and blocks, and a parallel authority
        # path would eventually disagree with it — with the disagreeing one
        # standing in front of the dangerous action.
        try:
            from friday_core.life.trust import trust

            ruling = trust().rule(name, risk)
            if ruling.raised:
                risk = ruling.effective_risk
        except Exception:  # noqa: BLE001 — never let context break a call
            pass
        
        # 1. R2 and R3 risk check
        if risk in ("R2", "R3"):
            user_text = getattr(self, "current_user_text", "")
            
            # Legacy bypasses
            auto_approve_r3 = False
            if hasattr(self.cfg, "tools") and hasattr(self.cfg.tools, "auto_approve_r3"):
                auto_approve_r3 = self.cfg.tools.auto_approve_r3
            elif os.getenv("AUTO_APPROVE_R3", "false").lower() == "true":
                auto_approve_r3 = True

            confirm_r2 = True
            if hasattr(self.cfg, "tools") and hasattr(self.cfg.tools, "confirm_r2"):
                confirm_r2 = self.cfg.tools.confirm_r2

            is_verbal_r2_ok = (risk == "R2" and (not confirm_r2 or self.is_user_confirming(user_text)))
            is_verbal_r3_ok = (risk == "R3" and auto_approve_r3)

            if not is_verbal_r2_ok and not is_verbal_r3_ok:
                conf_id = (args or {}).get("confirmation_id")
                
                async def _check_confirmation(cid: str) -> str | None:
                    from friday_core.database import async_session_maker, PendingConfirmation
                    from sqlalchemy import select
                    import uuid
                    import datetime
                    
                    try:
                        uid = uuid.UUID(cid)
                    except ValueError:
                        return "invalid confirmation ID format."
                        
                    async with async_session_maker() as session:
                        stmt = select(PendingConfirmation).where(PendingConfirmation.id == uid)
                        res = await session.execute(stmt)
                        c = res.scalar_one_or_none()
                        if not c:
                            return "confirmation ID not found."
                        if c.status != "approved":
                            return f"confirmation is in status '{c.status}', not approved."
                        if c.expires_at < datetime.datetime.utcnow():
                            c.status = "expired"
                            await session.commit()
                            return "confirmation ID has expired."
                        if c.tool_name != name:
                            return "confirmation tool name mismatch."
                            
                        # Mark it used
                        c.status = "used"
                        await session.commit()
                        return None
                        
                if conf_id:
                    from friday_core.database import run_db_sync
                    err_msg = run_db_sync(_check_confirmation(conf_id))
                    if err_msg:
                        return f"Error: Tool '{name}' cannot proceed. {err_msg}"
                    args = {k: v for k, v in args.items() if k != "confirmation_id"}
                else:
                    async def _create_pending():
                        from friday_core.database import async_session_maker, PendingConfirmation
                        import datetime
                        async with async_session_maker() as session:
                            clean_args = {k: v for k, v in (args or {}).items() if k != "confirmation_id"}
                            c = PendingConfirmation(
                                tool_name=name,
                                args=clean_args,
                                status="pending",
                                expires_at=datetime.datetime.utcnow() + datetime.timedelta(minutes=5)
                            )
                            session.add(c)
                            await session.commit()
                            return str(c.id)
                            
                    from friday_core.database import run_db_sync
                    cid = run_db_sync(_create_pending())
                    clean_args = {k: v for k, v in (args or {}).items() if k != "confirmation_id"}
                    self.last_blocked_call = {"name": name, "args": clean_args}
                    if risk == "R3":
                        return f"Error: Tool '{name}' is classified as a high-risk R3 system operation. Explicit local approval is required but auto-approval is disabled. REQUIRES_CONFIRMATION:{cid}"
                    return (
                        f"Error: Tool '{name}' is a medium-risk action that requires verbal confirmation. "
                        f"Please explain to the user what you are about to do (e.g. 'I need to perform {name}') "
                        f"and ask them if you should proceed. Stop and wait for their response. REQUIRES_CONFIRMATION:{cid}"
                    )

        # Reaching here means either risk is R0/R1, or the R2/R3 gate above
        # was satisfied (verbal confirmation or a valid confirmation_id) —
        # either way, any previously blocked call is no longer pending.
        self.last_blocked_call = None

        # 3. Call the actual tool function
        with self._registry_lock:
            mcp_target = self._mcp_map.get(name)
            builtin_target = self._tools.get(name)

        def _invoke() -> str:
            if mcp_target is not None:
                server, tool = mcp_target
                return self.mcp.call(server, tool, args)
            if builtin_target is None:
                return self._unknown_tool(name)
            try:
                fn = builtin_target[1]
                import inspect
                sig = inspect.signature(fn)
                has_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD
                                 for p in sig.parameters.values())
                if not has_kwargs:
                    valid_args = {k: v for k, v in (args or {}).items()
                                  if k in sig.parameters}
                else:
                    valid_args = args or {}
                missing = [
                    pname for pname, param in sig.parameters.items()
                    if pname != "self"
                    and param.default is inspect.Parameter.empty
                    and param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD,
                                       inspect.Parameter.KEYWORD_ONLY)
                    and pname not in valid_args
                ]
                if missing:
                    # She called set_reminder(title=..., message=..., at=...)
                    # when the parameter is `text`. Unknown keys are dropped
                    # above, so `text` was simply absent and the call died on
                    # a raw Python TypeError:
                    #   _set_reminder() missing 1 required positional argument
                    # She read that as the tool being unavailable, told boss
                    # so, and never retried — his water reminder was never
                    # set. A wrong argument name is a recoverable mistake, but
                    # only if the error says which name was wanted.
                    accepted = [pn for pn in sig.parameters if pn != "self"]
                    dropped = [k for k in (args or {}) if k not in sig.parameters]
                    detail = (f"call it again with {', '.join(missing)}. "
                              f"it takes: {', '.join(accepted)}.")
                    if dropped:
                        detail += f" (ignored: {', '.join(dropped)})"
                    return f"tool {name} needs {', '.join(missing)} — {detail}"
                return str(fn(**valid_args))
            except Exception as e:  # noqa: BLE001
                return f"tool {name} failed: {e}"

        # Long jobs detach and report back (P1.4.5, `first.talk.md` §13-14),
        # but ONLY here — after the risk gate above. §13's own diagram is
        # explicit about the order: the kernel authorizes, and THEN execution
        # becomes durable and asynchronous. Detaching first would turn every
        # confirmation prompt into a race the user cannot win.
        result = self._run_maybe_detached(name, _invoke)

        # What that call MEANT, as structure (Phase 2 Workstream C). Every
        # call publishes an ACTION so the causal chain is readable; only tools
        # whose job is to CHECK something also publish an OBSERVATION, because
        # recording every tool result as a belief would fill the ledger with
        # output nobody asserted.
        try:
            from friday_core.cognition.observe import observe_tool
            from friday_core.observability.context import current

            _ctx = current()
            observe_tool(name, args, result, risk=risk,
                         trace_id=getattr(_ctx, "trace_id", "") or "")
        except Exception:  # noqa: BLE001 — bookkeeping never breaks a turn
            pass

        # 4. Write audit log record — off the calling thread. This used to be a
        # synchronous open+write+close (plus an os.makedirs stat on every single
        # call) on the hot path for EVERY tool call, including trivial R0 reads.
        # Audit entries don't need to land before the tool call returns — each
        # one carries its own timestamp, so ordering on disk doesn't matter.
        record = {
            "timestamp": _dt.datetime.utcnow().isoformat(),
            "tool": name,
            "arguments": args,
            "risk_level": risk,
            "result": str(result)[:1000],
        }
        threading.Thread(target=self._write_audit_record, args=(record,), daemon=True).start()

        return result

    def _write_audit_record(self, record: dict) -> None:
        try:
            if not self._audit_dir_ready:
                root = _safe_path_str(getattr(self.cfg, "_root", None))
                log_dir = Path(root).parent / "logs" if root else Path("logs")
                os.makedirs(log_dir, exist_ok=True)
                self._audit_log_path = log_dir / "audit.jsonl"
                self._audit_dir_ready = True
            with open(self._audit_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
        except Exception:
            pass

    def add(self, schema: dict, fn) -> None:
        if not isinstance(schema, dict) or not isinstance(schema.get("function"), dict):
            raise ArgumentSchemaPolicyError("tool schema must contain a function object")
        registered = dict(schema)
        function = dict(schema["function"])
        function["parameters"] = normalize_argument_schema(function.get("parameters"))
        registered["function"] = function
        with self._registry_lock:
            self._tools[function["name"]] = (registered, fn)

    # ── MCP tools (auto-discovered) ────────────────────────────────────────
    def _register_mcp(self):
        self._mcp_meta: dict[str, dict] = {}
        if self.mcp is None:
            return
        if hasattr(self.mcp, "add_tools_changed_callback"):
            self.mcp.add_tools_changed_callback(self.refresh_mcp_tools)
        self.refresh_mcp_tools(notify=False)
        if self._mcp_map:
            print(f"[tools] exposed {len(self._mcp_map)} mcp tools to the brain")

    def _is_mcp_excluded(self, exposed_name: str, server: str) -> bool:
        """Glob match against the exposed name or `server:name`."""
        if not self._mcp_exclude:
            return False
        from fnmatch import fnmatch

        low, qualified = exposed_name.lower(), f"{server}:{exposed_name}".lower()
        return any(fnmatch(low, p) or fnmatch(qualified, p) for p in self._mcp_exclude)

    def _trim_description(self, description: str) -> str:
        """Cap a tool description so the per-turn prefill tax stays bounded.

        Cuts at a word boundary — a description sliced mid-word reads as
        corrupt to the model and can only hurt tool selection.
        """
        text = (description or "").strip()
        if self._mcp_desc_limit <= 0 or len(text) <= self._mcp_desc_limit:
            return text
        cut = text[:self._mcp_desc_limit]
        space = cut.rfind(" ")
        if space > self._mcp_desc_limit // 2:
            cut = cut[:space]
        return cut.rstrip(" ,;:.") + "…"

    def refresh_mcp_tools(self, *, notify: bool = True) -> None:
        """Atomically rebuild exposed MCP schemas after disconnect/reconnect."""
        if self.mcp is None:
            return
        snapshot_fn = getattr(self.mcp, "tools_snapshot", None)
        discovered = snapshot_fn() if callable(snapshot_fn) else list(self.mcp.tools)

        with self._registry_lock:
            builtin_names = set(self._tools)
            refreshed_map: dict[str, tuple[str, str]] = {}
            refreshed_meta: dict[str, dict] = {}
            schema_rejections: dict[str, str] = {}
            for t in discovered:
                name = t["name"]
                # avoid clashing with built-ins or another MCP server
                if name in builtin_names or name in refreshed_map:
                    name = f"{t['server']}_{name}"
                if self._is_mcp_excluded(name, t["server"]):
                    continue
                try:
                    argument_schema = normalize_argument_schema(t["schema"])
                except ArgumentSchemaPolicyError as exc:
                    schema_rejections[f"{t['server']}:{t['name']}"] = str(exc)
                    continue
                refreshed_map[name] = (t["server"], t["name"])
                refreshed_meta[name] = {
                    "description": self._trim_description(t["description"]),
                    "schema": argument_schema,
                }
            changed = refreshed_map != self._mcp_map or refreshed_meta != self._mcp_meta
            self._mcp_map = refreshed_map
            self._mcp_meta = refreshed_meta
            self._schema_rejections = schema_rejections
            callbacks = tuple(self._schema_change_callbacks) if changed and notify else ()

        for callback in callbacks:
            try:
                callback()
            except Exception:  # noqa: BLE001
                pass

    # ── default tools ─────────────────────────────────────────────────────
    def _register_defaults(self):
        self.add(_schema("get_time", "get the current local date and time", {}), self._get_time)

        # Interoception (P3.2.1). Deliberately a STATE tool so its answer
        # becomes a belief with observation authority — "how am I running" is
        # a claim about the world she is entitled to make, because she
        # measured it.
        self.add(
            _schema(
                "self_status_check",
                "sense your own internal state — gpu, vram and who is holding "
                "it, cpu, ram, disk, and your own stt/llm/tts latencies. use "
                "this whenever boss asks how you are running, why you are "
                "slow, or whether something is wrong with you. answers from "
                "measurements, not from guessing.",
                {},
            ),
            self._self_status_check,
        )

        self.add(
            _schema(
                "explain_last_failure",
                "explain why the previous turn did not work — use this whenever "
                "boss asks why you didn't answer, why nothing happened, why you "
                "went quiet, or what went wrong. reads the recorded causal trace "
                "of the last turn; never guess at the reason yourself.",
                {},
            ),
            self._explain_last_failure,
        )

        self.add(
            _schema(
                "take_note",
                "append a note to the user's notes file for later",
                {"text": _p("string", "the note text to save")},
                required=["text"],
            ),
            self._take_note,
        )

        self.add(
            _schema(
                "save_document",
                "save a summary, document, plan, article, or any substantial written "
                "output to the friday-notes folder as a timestamped markdown file. "
                "use this whenever you produce writing worth keeping, instead of only "
                "putting it in the spoken reply.",
                {
                    "title": _p("string", "a short title for the document"),
                    "content": _p("string", "the full markdown content to save"),
                    "kind": _p("string", "optional category, e.g. summary, plan, note, code"),
                },
                required=["title", "content"],
            ),
            self._save_document,
        )

        if self.chief is not None:
            self.add(_schema("add_goal", "add a goal boss wants to track (e.g. 'finish crm mvp')",
                     {"title": _p("string", "the goal"), "due": _p("string", "optional due date")},
                     required=["title"]), self._add_goal)
            self.add(_schema("set_goal_progress", "update how far along a goal is (0-100%)",
                     {"goal": _p("string", "goal name or id"), "progress": _p("integer", "0-100")},
                     required=["goal", "progress"]), self._set_goal_progress)
            self.add(_schema("list_goals", "list boss's goals and their progress", {}), self._list_goals)
            self.add(_schema("add_task", "add a to-do task, optionally linked to a goal",
                     {"title": _p("string", "the task"), "due": _p("string", "optional due date"),
                      "goal": _p("string", "optional goal it belongs to")}, required=["title"]), self._add_task)
            self.add(_schema("complete_task", "mark a task done", {"task": _p("string", "task name or id")},
                     required=["task"]), self._complete_task)
            self.add(_schema("list_tasks", "list tasks (open by default)",
                     {"which": _p("string", "open | done | all")}), self._list_tasks)
            self.add(_schema("daily_brief", "give boss his morning brief: priorities from goals + tasks", {}),
                     self._daily_brief)
            self.add(_schema("weekly_review", "produce a weekly review of progress and save it", {}),
                     self._weekly_review)
            self.add(_schema("what_did_i_miss", "summarize what happened while boss was away",
                     {"hours": _p("number", "how many hours back to look")}), self._what_missed)
            # ── focus / reminders / nap ──
            self.add(_schema("start_focus", "start a pomodoro / focus timer; friday announces the "
                     "break when it ends",
                     {"minutes": _p("integer", "length, default 25"),
                      "task": _p("string", "what boss is focusing on")}), self._start_focus)
            self.add(_schema("focus_status", "how much time is left on the focus timer", {}),
                     self._focus_status)
            self.add(_schema("stop_focus", "stop the focus timer", {}), self._stop_focus)
            self.add(_schema("set_reminder", "set a reminder or recurring cron job. 'at' can be "
                     "'+25m', '+2h', '15:30', or '3pm'. repeat: once | daily | weekdays | weekly.",
                     {"text": _p("string", "what to remind"), "at": _p("string", "when"),
                      "repeat": _p("string", "once|daily|weekdays|weekly")},
                     required=["text", "at"]), self._set_reminder)
            self.add(_schema("list_reminders", "list boss's reminders and recurring jobs", {}),
                     self._list_reminders)
            self.add(_schema("cancel_reminder", "cancel a reminder by name or id",
                     {"which": _p("string", "reminder name or id")}, required=["which"]),
                     self._cancel_reminder)
            self.add(_schema("nap_mode", "boss is taking a nap / stepping away — watch things and "
                     "brief him when he's back (use what_did_i_miss on return)", {}), self._nap_mode)
            self.add(_schema("start_nightops", "starts a new NightOps autonomous execution session", {}),
                     self._start_nightops)
            self.add(_schema("get_nightops_report", "returns the morning report / summary of what happened overnight", {}),
                     self._nightops_report)

        if self.phone is not None:
            self.add(_schema("phone_status", "check boss's phone — battery, charging, current app, "
                     "screen, location (from the companion app)", {}), self._phone_status)
            self.add(_schema("phone_notifications", "read the latest notifications on boss's phone "
                     "(whatsapp, email, etc.)", {"count": _p("integer", "how many to show")}),
                     self._phone_notifications)
            self.add(_schema("notify_phone", "send a message/notification to boss's phone",
                     {"text": _p("string", "the message to push to the phone")}, required=["text"]),
                     self._notify_phone)
            # ── control the phone ──
            self.add(_schema("phone_open_app", "open/launch an app on boss's phone by name "
                     "(e.g. whatsapp, youtube, spotify, settings)",
                     {"name": _p("string", "the app name")}, required=["name"]), self._phone_open_app)
            self.add(_schema("phone_call", "place a call from boss's phone to a contact name or "
                     "phone number",
                     {"to": _p("string", "contact name or phone number")}, required=["to"]),
                     self._phone_call)
            self.add(_schema("phone_text", "send an sms text from boss's phone",
                     {"to": _p("string", "contact name or number"), "message": _p("string", "the text")},
                     required=["to", "message"]), self._phone_text)
            self.add(_schema("phone_open_url", "open a web link in boss's phone browser",
                     {"url": _p("string", "full url")}, required=["url"]), self._phone_open_url)
            self.add(_schema("phone_uninstall", "uninstall an app from boss's phone by name "
                     "(the phone will ask boss to confirm)",
                     {"name": _p("string", "the app name")}, required=["name"]), self._phone_uninstall)
            self.add(_schema("phone_apps", "list the apps installed on boss's phone", {}),
                     self._phone_apps)

        if self.vision is not None:
            self.add(
                _schema(
                    "see_camera",
                    "look at BOSS HIMSELF through the webcam — his FACE, expression, physical "
                    "appearance, the room, anything he holds up to show you. use for: 'can you "
                    "see me', 'what do i look like', 'how do i look', physical/appearance "
                    "questions. do NOT use this alone for 'what am i doing' or anything about his "
                    "WORK — the camera only shows his face/room, not his screen. use see_screen or "
                    "look_around for that.",
                    {"question": _p("string", "what to look for / answer about boss via the camera")},
                ),
                self._see_camera,
            )
            self.add(
                _schema(
                    "see_screen",
                    "look at the COMPUTER MONITOR — code, a browser, a pdf, an error, a design, an "
                    "app. use this for anything about his WORK/ACTIVITY: 'what am i doing', 'what "
                    "am i working on', 'am i doing this right', errors, what's open — these are "
                    "screen questions, not camera questions.",
                    {
                        "question": _p("string", "what to answer about the screen"),
                        "monitor": _p("integer", "which monitor (1 = primary, 2 = second)"),
                    },
                ),
                self._see_screen,
            )
            self.add(
                _schema(
                    "look_around",
                    "the FULL picture: camera (his presence/posture) + every monitor (his actual "
                    "work), combined in one look. prefer this over see_camera whenever the question "
                    "is about his overall activity ('what am i up to', 'am i focused', 'how's my "
                    "day going') rather than just his face.",
                    {"question": _p("string", "the question to answer from all views")},
                ),
                self._look_around,
            )
            self.add(
                _schema(
                    "read_mood",
                    "glance at boss through the camera and read his apparent mood/energy "
                    "(focused, tired, stressed, happy…). use when you want to gauge how he's "
                    "doing so you can adapt your tone, or when he asks how he seems.",
                    {},
                ),
                lambda: self.vision.read_mood(),
            )

        if self.persona is not None:
            self.add(
                _schema(
                    "update_soul",
                    "permanently change how you behave when the user tells you to act "
                    "differently from now on. pass the new behaviour rule.",
                    {"rule": _p("string", "the new behaviour rule, e.g. 'always reply in hindi'")},
                    required=["rule"],
                ),
                self._update_soul,
            )

        self.add(
            _schema(
                "list_directory",
                "list files and folders in a directory on the user's computer",
                {"path": _p("string", "absolute or relative directory path; defaults to home")},
            ),
            self._list_directory,
        )

        self.add(
            _schema(
                "open_url",
                "open a website in the default browser",
                {"url": _p("string", "full url including https://")},
                required=["url"],
            ),
            self._open_url,
        )

        # `web: {enabled: false}` really means offline: none of these exist then
        web_on = getattr(getattr(self.cfg, "web", None), "enabled", True)
        if web_on:
            self.add(
                _schema(
                    "web_search",
                    "search the internet (duckduckgo) for current information and return top results",
                    {"query": _p("string", "the search query")},
                    required=["query"],
                ),
                self._web_search,
            )

            self.add(
                _schema(
                    "fetch_url",
                    "fetch and read the text content of a specific web page",
                    {"url": _p("string", "full url including https://")},
                    required=["url"],
                ),
                self._fetch_url,
            )

            # ── youtube (native, no api key) ──
            self.add(_schema("youtube_search", "search youtube and return the top videos",
                     {"query": _p("string", "what to search")}, required=["query"]), self._yt_search)
            self.add(_schema("youtube_play", "play a youtube video — opens the top result for a query "
                     "(or a direct url) in the browser. great for music.",
                     {"query": _p("string", "song/video to play, or a youtube url")},
                     required=["query"]), self._yt_play)
            self.add(_schema("youtube_summarize", "fetch a youtube video's transcript so you can "
                     "summarize it for boss",
                     {"video": _p("string", "youtube url or search terms")}, required=["video"]),
                     self._yt_summarize)

        if self.memory is not None:
            self.add(
                _schema(
                    "remember",
                    "save something durable to your SECOND BRAIN (the Obsidian vault) as a linked "
                    "note. use `type` to file it (person/project/concept/note) and `links` to "
                    "connect it to related notes by their titles, so your knowledge graph grows. "
                    "if a note with the same title exists it grows instead of duplicating.",
                    {
                        "text": _p("string", "the content to remember"),
                        "title": _p("string", "short note title (becomes the [[link]] name)"),
                        "type": _p("string", "person | project | concept | note (default note)"),
                        "tags": _p("string", "comma-separated tags, e.g. 'ml,crm'"),
                        "links": _p("string", "comma-separated related note titles to [[wikilink]]"),
                    },
                    required=["text"],
                ),
                self._remember,
            )
            self.add(
                _schema(
                    "journal",
                    "add an entry to today's daily note in your second brain — a running log of "
                    "what happened, decisions, what boss did. use it to capture the day.",
                    {"text": _p("string", "the journal entry")},
                    required=["text"],
                ),
                self._journal,
            )
            self.add(
                _schema(
                    "recall",
                    "search your second brain / the user's notes for relevant information",
                    {"query": _p("string", "what to look up in memory")},
                    required=["query"],
                ),
                self._recall,
            )

        # Conversation memory is a different thing from vault memory, and boss
        # asks for it by the same word. Registered unconditionally: it needs
        # the brain, not the vault, so it works even with memory disabled.
        self.add(
            _schema(
                "recall_conversation",
                "look back at what YOU and boss actually said earlier in THIS "
                "conversation — his exact words and yours. use this whenever he "
                "asks what you were talking about, what he just told you, what "
                "you asked him, or says you have forgotten something or tells "
                "you to check your memory. this is the conversation itself, not "
                "the notes in the vault — for notes use `recall`.",
                {"query": _p("string",
                             "optional words to look for; leave empty to get "
                             "the recent conversation in order")},
            ),
            self._recall_conversation,
        )

        if getattr(self.cfg.tools, "allow_open_app", True):
            self.add(
                _schema(
                    "open_app",
                    "launch a desktop application or URL on boss's linux pc. "
                    "for websites/URLs use xdg-open (e.g. xdg-open https://youtube.com). "
                    "for apps use their binary name (e.g. spotify, code, firefox, nautilus). "
                    "ALWAYS actually call this tool — never write the command as text.",
                    {"name": _p("string", "app binary name or full URL to open")},
                    required=["name"],
                ),
                self._open_app,
            )

        if getattr(self.cfg.tools, "allow_shell", False):
            self.add(
                _schema(
                    "run_shell",
                    "FULL TERMINAL ACCESS — a real, persistent shell on boss's linux pc. run ANY "
                    "command and get the output. use 'xdg-open <url>' to open websites/YouTube/Spotify in a browser. "
                    "install things, manage files/processes, git, python, pip, docker, build/run projects, anything. "
                    "THE WORKING DIRECTORY PERSISTS between calls — `cd <dir>` in one call sticks for the next. "
                    "for long-running things (servers, training, watchers) pass background=true so it doesn't block. "
                    "ALWAYS actually call this tool — never write the shell command as text.",
                    {"command": _p("string", "the shell command line to execute (e.g. 'xdg-open https://youtube.com')"),
                     "cwd": _p("string", "optional one-off working directory (overrides the session dir)"),
                     "timeout": _p("integer", "max seconds to WAIT for it to finish before giving up "
                                   "(default 240). use 600-1800 for slow installs/builds like "
                                   "create-react-app, npm install, pip install, docker build."),
                     "background": _p("boolean", "true = start detached and return immediately (servers/watchers)")},
                    required=["command"],
                ),
                self._run_shell,
            )

        if self.learner is not None and web_on:
            self.add(
                _schema("learn_about",
                        "EXPLORE and learn a topic on your own — research it on the web, understand "
                        "it, and SAVE it to your memory so you know it from now on. use for 'go learn "
                        "about X', 'read up on X', or when you hit something you don't know and want "
                        "to actually understand it (a concept, physics/maths idea, a library, a tool).",
                        {"topic": _p("string", "the thing to go learn")}, required=["topic"]),
                self._learn_about,
            )
            self.add(
                _schema("remember_to_learn",
                        "add a topic to your curiosity list to study later when you're idle (you'll "
                        "research it on your own and remember it).",
                        {"topic": _p("string", "the thing to look into later")}, required=["topic"]),
                self.learner.queue_topic,
            )

        if self.reflect_fn is not None:
            self.add(
                _schema("reflect_now",
                        "reflect on the day right now and update what you understand about boss "
                        "(patterns, preferences, how to help). use when he says 'reflect', 'what "
                        "have you learned about me', or at the end of a work session.", {}),
                lambda: self.reflect_fn(),
            )

        if self.habits is not None:
            self.add(
                _schema("check_patterns",
                        "list the recurring TASKS/COMMANDS you've recognized boss doing (regardless "
                        "of how he phrased them each time) and how many times each has come up. use "
                        "when he asks 'what patterns have you learned', 'what do i ask you a lot', "
                        "or 'what have you picked up from working with me'.",
                        {}),
                lambda: self.habits.digest(since_today=False),
            )

        if self.coder is not None:
            self.add(
                _schema("code_task",
                        "AUTONOMOUSLY write code for a task, then test & fix it in a loop until it "
                        "passes. use this for: 'write a script/program that …', 'implement X', "
                        "'build a function/algorithm and test it', 'fix this bug'. it plans, writes "
                        "the files, runs a test, reads the error (file+line), fixes the code, and "
                        "re-tests until green — then tells you where it is. give a clear task; "
                        "optionally a project name/path. ad-hoc tasks (no project given) use a plain "
                        "scratch folder — nothing touches git. ONLY pass project='friday' when boss "
                        "explicitly wants you to modify FRIDAY's own source code; that gets a real "
                        "reviewable git branch instead of a scratch folder.",
                        {"task": _p("string", "what to build, in detail"),
                         "project": _p("string", "optional project folder name or absolute path — "
                                       "pass 'friday' only to work on FRIDAY's own codebase")},
                        required=["task"]),
                self._code_task,
            )

        if self.skills is not None:
            self.add(
                _schema("list_skills",
                        "list the how-to skills you've learned (name + what each is for).", {}),
                lambda: self.skills.list_text(),
            )
            self.add(
                _schema("use_skill",
                        "read the full step-by-step how-to for one of your learned skills BEFORE "
                        "doing that kind of task (e.g. setting up a react app). always check for a "
                        "relevant skill first and follow it.",
                        {"name": _p("string", "the skill name")}, required=["name"]),
                self.skills.get,
            )
            self.add(
                _schema("learn_skill",
                        "save a NEW skill so you remember how to do something next time — when boss "
                        "teaches you, or when you work out a reliable way to do a task. keep the "
                        "steps concrete (exact commands).",
                        {"name": _p("string", "short skill name"),
                         "description": _p("string", "one line: when to use it"),
                         "steps": _p("string", "the step-by-step how-to")},
                        required=["name", "steps"]),
                self.skills.add,
            )

    # ── implementations ───────────────────────────────────────────────────
    def _self_status_check(self) -> str:
        """§4's question, answered from measurements.

        Returns the summary plus the readings that are not healthy. The whole
        list would be a dashboard; what she should SAY is the interpretation
        and whatever is wrong, which is the distinction §4 draws between this
        and printing nvidia-smi.
        """
        try:
            from friday_core.life.interoception import State, sense

            report = sense().read()
        except Exception as exc:  # noqa: BLE001
            return f"could not sense internal state: {exc}"

        lines = [report.describe()]
        notable = (report.in_state(State.CRITICAL)
                   + report.in_state(State.PRESSURED))
        for reading in notable:
            lines.append(f"  {reading}"
                         + (f"  ({reading.detail})" if reading.detail else ""))
        return "\n".join(lines)

    def _get_time(self) -> str:
        return _dt.datetime.now().strftime("%A %d %B %Y, %I:%M %p").lower()

    def _web_search(self, query: str = None,
                     # common aliases the model uses
                     q: str = None,
                     search_query: str = None,
                     search_term: str = None,
                     keywords: str = None,
                     # spurious pagination/filter kwargs to absorb silently
                     **_kwargs) -> str:
        query = query or q or search_query or search_term or keywords
        if not query:
            return "no search query provided."
        from . import web
        return web.search_text(query, max_results=5)

    def _yt_search(self, query: str = None,
                    # common aliases the model uses
                    search_term: str = None,
                    q: str = None,
                    search: str = None,
                    term: str = None,
                    keyword: str = None) -> str:
        query = query or search_term or q or search or term or keyword
        if not query:
            return "no search query provided."
        from . import youtube
        return youtube.search_text(query)

    def _yt_play(self, query: str = None,
                  # common aliases
                  search_term: str = None,
                  q: str = None,
                  search: str = None,
                  url: str = None) -> str:
        query = query or search_term or q or search or url
        if not query:
            return "no song or video specified."
        from . import youtube
        return youtube.play(query)

    def _yt_summarize(self, video: str) -> str:
        from . import youtube

        return youtube.transcript(video)

    def _fetch_url(self, url: str) -> str:
        from . import web

        return web.fetch_url(url)

    def _remember(self, text: str, title: str | None = None, type: str = "note",
                  tags: str | None = None, links: str | None = None) -> str:
        tg = [t.strip() for t in tags.split(",")] if isinstance(tags, str) and tags else tags
        lk = [l.strip() for l in links.split(",")] if isinstance(links, str) and links else links
        return self.memory.remember(text, title=title, type=type or "note", tags=tg, links=lk)

    def _journal(self, text: str) -> str:
        return self.memory.journal(text)

    def _recall(self, query: str) -> str:
        return self.memory.recall_text(query)

    #: How many recent exchanges recall_conversation reads back. Enough to
    #: cover more than fits in the model's own window, which is the whole
    #: point of asking.
    _CONVO_RECALL_TURNS = 40

    def _recall_conversation(self, query: str = "") -> str:
        """What was actually said in this conversation.

        Both halves matter. The rolling summary is what survives trimming and
        is the only record of the early session; the raw messages are exact
        and are the only place his precise words still exist.
        """
        brain = getattr(self, "brain", None)
        if brain is None:
            return ("i cannot reach the conversation record right now — say "
                    "what you need and i will take it from here.")

        lines = []
        summary = (getattr(brain, "_session_summary", "") or "").strip()
        if summary:
            lines.append("earlier in this conversation (summarised):")
            lines.append(summary)
            lines.append("")

        spoken = []
        for m in getattr(brain, "messages", [])[1:]:
            role = m.get("role")
            content = str(m.get("content") or "").strip()
            if not content:
                continue
            if role == "user":
                spoken.append(f"boss: {content}")
            elif role == "assistant":
                spoken.append(f"you: {content}")
        spoken = spoken[-self._CONVO_RECALL_TURNS:]

        q = (query or "").strip().lower()
        if q:
            terms = [t for t in re.split(r"\W+", q) if len(t) > 2]
            if terms:
                matched = [ln for ln in spoken
                           if any(t in ln.lower() for t in terms)]
                if matched:
                    lines.append(f"lines mentioning {query!r}:")
                    lines.extend(matched)
                    lines.append("")

        if spoken:
            lines.append("the exchange itself, oldest first:")
            lines.extend(spoken)

        if not lines:
            return ("nothing has been said in this conversation yet beyond "
                    "what you can already see.")
        return "\n".join(lines)

    def _save_document(self, title: str, content: str, kind: str = "note") -> str:
        # `notes_dir` is the current key. The two older names are accepted so an
        # un-migrated config keeps working instead of silently writing elsewhere,
        # which is exactly what used to happen when the key was `ak_notes_dir`
        # but the code read `friday_notes_dir`.
        tools_cfg = self.cfg.tools
        out_dir = (
            getattr(tools_cfg, "notes_dir", None)
            or getattr(tools_cfg, "friday_notes_dir", None)
            or getattr(tools_cfg, "ak_notes_dir", None)
            or "../friday-notes"
        )
        out = Path(out_dir)
        if not out.is_absolute():
            root = _safe_path_str(getattr(self.cfg, "_root", None), default=".")
            out = Path(root) / out  # type: ignore[attr-defined]
        out = out.resolve()
        out.mkdir(parents=True, exist_ok=True)
        now = _dt.datetime.now()
        slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:50] or "note"
        path = out / f"{now:%Y-%m-%d_%H%M%S}_{slug}.md"
        front = (
            f"---\ntitle: {title}\nkind: {kind}\n"
            f"created: {now:%Y-%m-%d %H:%M:%S}\n---\n\n"
        )
        body = content if content.lstrip().startswith("#") else f"# {title}\n\n{content}"
        path.write_text(front + body + "\n", encoding="utf-8")
        return f"saved to friday-notes/{path.name}"

    def _update_soul(self, rule: str) -> str:
        return self.persona.update_soul(rule)

    def _add_goal(self, title: str, due: str = None) -> str:
        return self.chief.add_goal(title, due)

    def _set_goal_progress(self, goal: str, progress: int) -> str:
        return self.chief.set_goal_progress(goal, progress)

    def _list_goals(self) -> str:
        return self.chief.list_goals()

    def _add_task(self, title: str, due: str = None, goal: str = None) -> str:
        return self.chief.add_task(title, due, goal)

    def _complete_task(self, task: str) -> str:
        return self.chief.complete_task(task)

    def _list_tasks(self, which: str = "open") -> str:
        return self.chief.list_tasks(which or "open")

    def _daily_brief(self) -> str:
        return self.chief.daily_brief()

    def _weekly_review(self) -> str:
        text = self.chief.weekly_review()
        self._save_document("weekly review", text, kind="review")
        return text

    def _what_missed(self, hours: float = 1.0) -> str:
        return self.chief.missed_summary(float(hours or 1))

    def _start_focus(self, minutes: int = 25, task: str = "") -> str:
        return self.chief.start_focus(int(minutes or 25), task or "")

    def _focus_status(self) -> str:
        return self.chief.focus_status()

    def _stop_focus(self) -> str:
        return self.chief.stop_focus()

    def _set_reminder(self, text: str, at: str, repeat: str = "once") -> str:
        return self.chief.add_reminder(text, at, repeat or "once")

    def _list_reminders(self) -> str:
        return self.chief.list_reminders()

    def _cancel_reminder(self, which: str) -> str:
        return self.chief.cancel_reminder(which)

    def _nap_mode(self) -> str:
        return self.chief.start_away()

    def _start_nightops(self) -> str:
        return self.chief.start_nightops()

    def _nightops_report(self) -> str:
        return self.chief.get_nightops_report()

    def _phone_status(self) -> str:
        return self.phone.status_text()

    def _phone_notifications(self, count: int = 8) -> str:
        return self.phone.notifications_text(int(count or 8))

    def _notify_phone(self, text: str) -> str:
        return self.phone.notify(text)

    def _phone_open_app(self, name: str) -> str:
        return self.phone.command({"type": "open_app", "name": name})

    def _phone_call(self, to: str) -> str:
        return self.phone.command({"type": "call", "to": to})

    def _phone_text(self, to: str, message: str) -> str:
        return self.phone.command({"type": "sms", "to": to, "text": message})

    def _phone_open_url(self, url: str) -> str:
        return self.phone.command({"type": "open_url", "url": url})

    def _phone_uninstall(self, name: str) -> str:
        return self.phone.command({"type": "uninstall", "name": name})

    def _phone_apps(self) -> str:
        return self.phone.command({"type": "list_apps"}, timeout=12)

    def _vision_task_context(self) -> str:
        """What boss is supposed to be working on right now, so vision answers are
        grounded in his REAL activity instead of describing pixels in a vacuum."""
        if self.chief is None:
            return ""
        try:
            t = self.chief.top_task()
        except Exception:  # noqa: BLE001
            t = None
        return f" he's currently working on: {t}." if t else ""

    def _see_camera(self, question: str = "") -> str:
        return self.vision.see_camera(question, context=self._vision_task_context())

    def _see_screen(self, question: str = "", monitor: int = 1) -> str:
        return self.vision.see_screen(question, int(monitor or 1), context=self._vision_task_context())

    def _look_around(self, question: str = "") -> str:
        return self.vision.look_around(question, context=self._vision_task_context())

    def _take_note(self, text: str) -> str:
        notes = Path(_safe_path_str(self.cfg.tools.notes_file, default="notes.md"))
        if not notes.is_absolute():
            root = _safe_path_str(getattr(self.cfg, "_root", None), default=".")
            notes = Path(root) / notes  # type: ignore[attr-defined]
        stamp = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
        with open(notes, "a", encoding="utf-8") as f:
            f.write(f"- [{stamp}] {text}\n")
        return "noted."

    def _list_directory(self, path: str | None = None) -> str:
        target = Path(path).expanduser() if path else Path.home()
        if not target.exists():
            return f"no such path: {target}"
        items = sorted(os.listdir(target))[:40]
        return f"{len(items)} items in {target}: " + ", ".join(items) if items else "empty folder."

    # Verified launching lives in friday.launch so tools.py and youtube.py
    # share one implementation of "did that really open?". Kept as a method
    # so it stays patchable per-registry in tests.
    @staticmethod
    def _launch_and_verify(cmd, shell: bool = False) -> tuple[bool, str]:
        return launch_and_verify(cmd, shell=shell)

    def _explain_last_failure(self) -> str:
        """Why the previous turn failed, from its recorded trace.

        Returns the DETERMINISTIC analysis. The model receives this as a tool
        result and phrases it, exactly like any other tool output — which is
        the same L2 boundary friday_core.observability.explain enforces:
        evidence may be summarised, never manufactured. The tool deliberately
        does not accept a "what do you think went wrong?" argument, because
        there is no version of that question the model should be answering
        from imagination.
        """
        from friday_core.observability.explain import explain_last_failure

        result = explain_last_failure()
        if result is None:
            return "no previous turn is recorded, so there is nothing to explain."
        diagnosis = result.diagnosis
        if not diagnosis.failed:
            return "the previous turn completed normally — nothing failed."
        confidence = f"{diagnosis.confidence:.0%} confident"
        if diagnosis.ambiguous:
            confidence += " (uncertain — several things failed at once)"
        return (f"{result.text} [{confidence}; evidence: "
                f"{'; '.join(diagnosis.evidence[:6])}]")

    def _open_url(self, url: str) -> str:
        ok, detail = open_in_browser(url)
        if ok:
            return f"opened {url}"
        return f"could not open {url}: {detail}"

    def _open_app(self, name: str) -> str:
        import platform
        name = (name or "").strip()
        if not name:
            return "no app or URL specified."
        # URLs and app: protocol links → always route via xdg-open
        is_url = name.startswith(("http://", "https://", "ftp://"))
        failures: list[str] = []
        if platform.system() != "Windows":
            # For a URL, xdg-open opens in the default browser.
            # For an app name, try the binary directly, then xdg-open.
            attempts = [["xdg-open", name]] if is_url else [[name], ["xdg-open", name]]
            for cmd in attempts:
                ok, detail = self._launch_and_verify(cmd)
                if ok:
                    return f"opened {name}."
                if detail:
                    failures.append(detail)
        else:
            try:
                os.startfile(name)  # type: ignore[attr-defined]
                return f"opened {name}."
            except Exception as e:  # noqa: BLE001
                failures.append(str(e))
        ok, detail = self._launch_and_verify(name, shell=True)
        if ok:
            return f"launched {name}."
        if detail:
            failures.append(detail)
        return f"could not open {name}: {failures[-1] if failures else 'launch failed'}"


    # detect a bare directory change so the session cwd persists like a real terminal
    _CD_RE = re.compile(r"""^\s*(?:cd|chdir|sl|set-location)\s+(?:/d\s+)?["']?(.+?)["']?\s*$""", re.I)

    def _run_shell(self, command: str | list[str] = None, cwd: str = None, background: bool = False,
                   timeout: float = None,
                   # common model aliases — the AI sometimes uses the wrong param name
                   cmd: str | list[str] = None,
                   shell: str | list[str] = None,
                   shell_command: str | list[str] = None,
                   args: str | list[str] = None) -> str:
        # resolve aliases so the model can't fail on a wrong parameter name
        command = command or cmd or shell or shell_command or args
        if command is None:
            return "no command given."
        if isinstance(command, list):
            import shlex
            command = shlex.join(command)
        command = (command or "").strip()
        if not command:
            return "no command given."
        base = self._resolve_cwd(cwd) if cwd else self._shell_cwd

        # 1) a plain `cd <dir>` -> just move the session working directory and persist it
        m = self._CD_RE.match(command)
        if m and not any(sep in command for sep in ("&&", "||", "|", ";", "&")):
            target = self._resolve_cwd(m.group(1), base)
            if os.path.isdir(target):
                self._shell_cwd = target
                return f"[cwd] {target}"
            return f"no such directory: {target}"

        # Check if Docker sandboxing is enabled in config or env
        sandbox_enabled = False
        if hasattr(self.cfg, "tools") and hasattr(self.cfg.tools, "sandbox_enabled"):
            sandbox_enabled = self.cfg.tools.sandbox_enabled
        elif os.getenv("SANDBOX_ENABLED", "false").lower() == "true":
            sandbox_enabled = True

        if sandbox_enabled:
            project_dir = str(Path(__file__).resolve().parent.parent.parent)
            image = "python:3.11-slim"
            if hasattr(self.cfg, "tools") and hasattr(self.cfg.tools, "sandbox_image"):
                image = self.cfg.tools.sandbox_image
            else:
                image = os.getenv("SANDBOX_IMAGE", image)

            abs_base = os.path.abspath(base)
            abs_proj = os.path.abspath(project_dir)

            container_cwd = "/workspace"
            if abs_base.startswith(abs_proj):
                rel = os.path.relpath(abs_base, abs_proj)
                if rel == ".":
                    container_cwd = "/workspace"
                else:
                    container_cwd = f"/workspace/{rel}"

            import shutil
            if not shutil.which("docker"):
                return "Error: Docker is not installed or not in PATH. Sandboxed execution failed."

            uid = os.getuid() if hasattr(os, "getuid") else 1000
            gid = os.getgid() if hasattr(os, "getgid") else 1000

            net = "none"
            if hasattr(self.cfg, "tools") and hasattr(self.cfg.tools, "sandbox_network"):
                net = self.cfg.tools.sandbox_network
            else:
                net = os.getenv("SANDBOX_NETWORK", "none")

            import shlex
            docker_cmd = [
                "docker", "run", "--rm",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                f"--network={net}",
                "-v", f"{abs_proj}:/workspace",
                "-w", container_cwd,
                "-u", f"{uid}:{gid}",
                image,
                "sh", "-c", command
            ]
            command = shlex.join(docker_cmd)

        # 2) background / long-running -> start detached, don't block
        if background:
            try:
                import platform
                kwargs: dict = {}
                if platform.system() == "Windows":
                    flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                    kwargs["creationflags"] = flags
                else:
                    kwargs["start_new_session"] = True
                p = subprocess.Popen(command, shell=True, cwd=base,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                     **kwargs)
                self._bg_procs.append(p)
                return f"started in background (pid {p.pid}) in {base}. check on it later with another command."
            except Exception as e:  # noqa: BLE001
                return f"couldn't start background task: {e}"

        # 3) normal run, captured, in the persistent session dir. the model can ask
        #    for a longer wait on slow installs/builds (capped at 30 min for safety).
        default_to = float(getattr(getattr(self.cfg, "tools", None), "shell_timeout", 240))
        timeout = min(1800.0, float(timeout)) if timeout else default_to
        limit = int(getattr(getattr(self.cfg, "tools", None), "shell_output_limit", 6000))
        run_id = getattr(self, "current_run_id", None)
        kernel = getattr(self, "kernel", None)

        try:
            import signal
            import platform

            p_kwargs = {}
            if platform.system() != "Windows":
                # Start in a new process group so we can kill the entire tree if needed
                p_kwargs["preexec_fn"] = os.setsid

            p = subprocess.Popen(
                command, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, cwd=base, **p_kwargs
            )
            if kernel and run_id:
                kernel.register_process(run_id, p)

            try:
                stdout, stderr = p.communicate(timeout=timeout)
                out = subprocess.CompletedProcess(command, p.returncode, stdout, stderr)
            except subprocess.TimeoutExpired:
                # Terminate the process group safely
                if platform.system() != "Windows" and hasattr(os, "killpg"):
                    try:
                        os.killpg(os.getpgid(p.pid), signal.SIGKILL)
                    except Exception:
                        p.kill()
                else:
                    p.kill()
                stdout, stderr = p.communicate()
                raise subprocess.TimeoutExpired(command, timeout, stdout, stderr)
            finally:
                if kernel and run_id:
                    kernel.unregister_process(run_id, p)

        except subprocess.TimeoutExpired:
            return f"command timed out after {timeout:.0f}s (try background=true for long tasks)."
        except Exception as e:  # noqa: BLE001
            return f"shell error: {e}"
        body = ((out.stdout or "") + (("\n" + out.stderr) if out.stderr else "")).strip()
        head = f"[exit {out.returncode}] " if out.returncode else ""
        if not body:
            # A command that exited nonzero did NOT finish successfully; saying
            # "done" told the model the opposite of what happened.
            return head + ("failed (no output)." if out.returncode else "done (no output).")
        return (head + body)[:limit]

    def _code_task(self, task: str, project: str = "") -> str:
        from . import logbook
        return self.coder.run(task, project=project, log=logbook.event)

    def _learn_about(self, topic: str) -> str:
        from friday_core.database import run_db_sync
        from friday_core.queue import enqueue_learn_job

        job_id = run_db_sync(enqueue_learn_job(topic))
        return f"Research task started in the background to learn about '{topic}' (job ID: {job_id}). I'll save a markdown explainer to your second brain and notify you once completed."

    def _resolve_cwd(self, path: str, base: str | None = None) -> str:
        base = base or self._shell_cwd
        path = os.path.expandvars(os.path.expanduser((path or "").strip().strip('"').strip("'")))
        if not os.path.isabs(path):
            path = os.path.join(base, path)
        return os.path.abspath(path)


# ── helpers to build openai/ollama-style function schemas ──────────────────
def _p(ptype: str, desc: str) -> dict:
    return {"type": ptype, "description": desc}


def _schema(name: str, desc: str, props: dict, required: list[str] | None = None) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": props,
                "required": required or [],
            },
        },
    }


def _schema_raw(name: str, desc: str, json_schema: dict) -> dict:
    """Wrap a tool's own JSON input schema (e.g. from MCP) into function format."""
    params = json_schema or {"type": "object", "properties": {}}
    if "type" not in params:
        params = {**params, "type": "object"}
    return {
        "type": "function",
        "function": {"name": name, "description": desc, "parameters": params},
    }
