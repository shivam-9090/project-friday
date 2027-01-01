"""MCP (Model Context Protocol) client manager — "USB-C for AI tools".

Instead of hand-coding every capability, FRIDAY connects to MCP servers
(filesystem, obsidian, browser, github, …). Each server's tools are discovered
at startup and exposed to gpt-oss automatically, so adding a capability is just
adding a server to config.yaml — no Python changes.

The MCP SDK is async; we run a private asyncio loop in a background thread and
expose synchronous `call()` so the (synchronous) brain/tool loop can use it.

Improvements over the original (Milestone A):
- Servers start CONCURRENTLY via asyncio.gather — one slow/broken server no
  longer blocks all the others.
- A background watchdog detects crashed sessions and reconnects them with
  exponential back-off (2 → 4 → 8 → … → 64 s, up to MAX_BACKOFF_S).
- Tools from a crashed server are removed immediately and re-added on reconnect
  so the brain always sees an accurate tool list.
"""
from __future__ import annotations

import asyncio
import os
import re
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def _unwrap_exc(exc: BaseException) -> BaseException:
    """Recursively unwrap an ExceptionGroup/BaseExceptionGroup down to the first
    real leaf exception.

    anyio (used by the MCP stdio transport) wraps server start-up failures in a
    BaseExceptionGroup, so the console otherwise just shows the useless
    "unhandled errors in a TaskGroup (1 sub-exception)". This digs out the
    actual cause (e.g. "not a git repository", "npx: command not found").

    ExceptionGroup is a builtin from Python 3.11+, but we don't rely on the type
    being importable — we just look for a ``.exceptions`` attribute, so this is
    safe on 3.11+ and degrades gracefully if the attribute is missing.
    """
    seen: set[int] = set()
    while True:
        subs = getattr(exc, "exceptions", None)
        if not subs or id(exc) in seen:
            return exc
        seen.add(id(exc))
        exc = subs[0]


# Maximum back-off between reconnect attempts (seconds)
_MAX_BACKOFF_S = 64
# How often the watchdog checks for dead sessions (seconds)
_WATCHDOG_INTERVAL_S = 10

#: What to install when a launcher is missing. Naming the RUNTIME rather than
#: the binary is the useful part: "npx: not found" sends people looking for
#: npx, which is not a thing you install.
_RUNTIME_HINTS = {
    "npx": "install Node.js (npx ships with it)",
    "node": "install Node.js",
    "uvx": "install uv (https://docs.astral.sh/uv/)",
    "uv": "install uv (https://docs.astral.sh/uv/)",
    "docker": "install Docker, or start the daemon",
    "python": "python not on PATH for the MCP subprocess",
}


def build_manager(cfg) -> "MCPManager":
    """Make a manager for the servers in config.yaml that are switched on.

    Fills the {placeholder}s in each command, its arguments and its environment.
    Nothing is started yet: call start(), or start_in_background().
    """
    root = cfg._root  # type: ignore[attr-defined]  # = backend/
    ws = Path(cfg.mcp.workspace)
    if not ws.is_absolute():
        ws = (root / ws).resolve()
    ws.mkdir(parents=True, exist_ok=True)

    # the overall work area (new-model-ai) = backend/../..
    project_root = root.parent.parent

    # path placeholders usable in any server's command / args / env
    subs = {
        "{workspace}": str(ws),
        "{projectroot}": str(project_root),  # the folder that contains this repo
        "{repo}": str(root.parent),          # this repo, whatever it was cloned as
        "{backend}": str(root),              # the backend/ folder (our own servers live here)
        "{python}": sys.executable,          # the venv python running the backend
        "{home}": str(Path.home()),
    }

    def fill(a: str) -> str:
        a = str(a)
        for k, v in subs.items():
            a = a.replace(k, v)
        # ${VAR} -> value from the process environment. secrets (api tokens)
        # live in the env, NEVER in config.yaml (which is committed to git).
        a = re.sub(r"\$\{(\w+)\}", lambda m: os.environ.get(m.group(1), ""), a)
        return a

    servers = {}
    for name, sc in vars(cfg.mcp.servers).items():
        d = vars(sc) if not isinstance(sc, dict) else dict(sc)
        if not d.get("enabled", True):
            continue
        args = [fill(a) for a in d.get("args", [])]
        env = None
        if d.get("env"):
            raw_env = d["env"] if isinstance(d["env"], dict) else vars(d["env"])
            env = {k: fill(v) for k, v in raw_env.items()}
        servers[name] = {
            "command": fill(d["command"]),
            "args": args,
            "env": env,
            "cwd": d.get("cwd"),
            "timeout": d.get("timeout", 60),
        }
    return MCPManager(servers)


def _from_saved_copy(cfg: dict) -> dict | None:
    """The same server, started from the copy uvx or npx already downloaded.

    Both ask the internet for a newer version first and give up without an
    answer, so a server that worked yesterday did not start offline.
    """
    args = list(cfg.get("args", []))
    if cfg.get("command") not in ("uvx", "npx") or "--offline" in args:
        return None
    return {**cfg, "args": ["--offline", *args]}


class MCPManager:
    def __init__(self, servers_cfg: dict):
        # servers_cfg: name -> {command, args, env, cwd, timeout}
        self.servers_cfg = servers_cfg or {}
        self.sessions: dict[str, ClientSession] = {}
        self.tools: list[dict] = []  # {server, name, description, schema}
        self._tools_lock = threading.RLock()
        self._tools_changed_callbacks: list[Callable[[], None]] = []
        self._errors: dict[str, Exception] = {}
        self._tasks: list[asyncio.Task] = []
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run_loop, name="mcp-loop", daemon=True)
        self._stop: asyncio.Event | None = None
        # back-off state per server: name -> next_retry_delay_s
        self._backoff: dict[str, float] = {}

    # ── lifecycle ──────────────────────────────────────────────────────────
    def _run_loop(self):
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def start(self, timeout: float = 90.0):
        if not self.servers_cfg:
            return
        self._thread.start()
        fut = asyncio.run_coroutine_threadsafe(self._connect_all(), self._loop)
        try:
            fut.result(timeout=timeout)
        except Exception as e:  # noqa: BLE001 — never block FRIDAY boot on MCP
            print(f"[mcp] startup error: {e}")
        ok = sorted(self.sessions)
        bad = sorted(self._errors)
        print(f"[mcp] connected={ok or 'none'}  failed={bad or 'none'}  tools={len(self.tools)}")
        for line in self.explain_failures():
            print(f"[mcp] {line}")
        # Start background watchdog to reconnect failed/crashed servers
        asyncio.run_coroutine_threadsafe(self._watchdog(), self._loop)

    def start_in_background(self) -> None:
        """Connect without holding up the caller. Tools appear as servers answer
        (the first start may have to download them)."""
        threading.Thread(target=self.start, name="mcp-start", daemon=True).start()

    def explain_failures(self) -> list[str]:
        """Why the failed servers failed, grouped by cause.

        `failed=['browser', 'context7', 'filesystem', 'memory-graph',
        'sequential-thinking']` is five lines of alarm for one fact: node is
        not installed on this machine, and every one of those servers is
        launched with npx. Read as five problems it looks like MCP is broken;
        read as one it is a missing runtime and a one-line fix.

        Grouping by the LAUNCHER rather than by the error text is what makes
        that visible — the five errors are five different FileNotFoundError
        messages naming five different packages, and nothing in them says the
        word "node".
        """
        if not self._errors:
            return []

        missing: dict[str, list[str]] = {}
        other: list[str] = []
        for name in sorted(self._errors):
            exc = self._errors[name]
            command = str((self.servers_cfg.get(name) or {}).get("command") or "?")
            if isinstance(exc, FileNotFoundError) or "No such file or directory" in str(exc):
                missing.setdefault(command, []).append(name)
            else:
                other.append(f"{name}: {type(exc).__name__}: {exc}")

        lines = []
        for command, names in sorted(missing.items()):
            runtime = _RUNTIME_HINTS.get(command, command)
            lines.append(
                f"{len(names)} server(s) need `{command}` and it is not "
                f"installed: {', '.join(names)} — {runtime}")
        lines.extend(other)
        return lines

    async def _connect_all(self):
        """Start ALL servers concurrently — one failing does not block the rest."""
        self._stop = asyncio.Event()
        tasks = [
            self._connect_one(name, cfg)
            for name, cfg in self.servers_cfg.items()
        ]
        # gather with return_exceptions=True so one failure doesn't cancel others
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for name, result in zip(self.servers_cfg, results):
            if isinstance(result, BaseException) and name not in self._errors:
                leaf = _unwrap_exc(result)
                self._errors[name] = leaf
                print(f"[mcp] '{name}' failed: {leaf}")

    async def _connect_one(self, name: str, cfg: dict):
        """Connect one MCP server. Raises on failure so _connect_all can record it."""
        try:
            await self._start_server(name, cfg)
        except Exception:
            saved = _from_saved_copy(cfg)
            if saved is None:
                raise
            await self._start_server(name, saved)

    async def _start_server(self, name: str, cfg: dict):
        params = StdioServerParameters(
            command=cfg["command"],
            args=cfg.get("args", []),
            env=cfg.get("env") or None,
            cwd=cfg.get("cwd"),
        )
        started = asyncio.Event()
        self._errors.pop(name, None)

        async def runner():
            try:
                async with stdio_client(params) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        listed = await session.list_tools()
                        self.sessions[name] = session
                        discovered = [
                            {
                                "server": name,
                                "name": tool.name,
                                "description": tool.description or "",
                                "schema": tool.inputSchema
                                or {"type": "object", "properties": {}},
                            }
                            for tool in listed.tools
                        ]
                        self._replace_server_tools(name, discovered)
                        # Clear any error record now that we're connected
                        self._errors.pop(name, None)
                        self._backoff[name] = 2.0   # reset back-off on success
                        started.set()
                        await self._stop.wait()  # keep session open until shutdown
            except Exception as e:  # noqa: BLE001
                self._errors[name] = _unwrap_exc(e)
                self._remove_tools(name)
                self.sessions.pop(name, None)
                started.set()   # unblock the waiter so startup can continue

        task = self._loop.create_task(runner())
        self._tasks.append(task)
        await asyncio.wait_for(started.wait(), timeout=cfg.get("timeout", 60))
        if name in self._errors:
            raise self._errors[name]

    def _remove_tools(self, server: str):
        """Remove all tools registered for a given server (called before reconnect)."""
        self._replace_server_tools(server, [])

    def _replace_server_tools(self, server: str, tools: list[dict]) -> None:
        """Atomically publish one server's freshly discovered tool generation."""
        with self._tools_lock:
            previous = [tool for tool in self.tools if tool["server"] == server]
            if previous == tools:
                return
            self.tools = [
                tool for tool in self.tools if tool["server"] != server
            ] + list(tools)
        self._notify_tools_changed()

    def tools_snapshot(self) -> list[dict]:
        """Return a stable copy for readers outside the MCP event-loop thread."""
        with self._tools_lock:
            return list(self.tools)

    def add_tools_changed_callback(self, callback: Callable[[], None]) -> None:
        """Subscribe to atomic tool-generation changes."""
        with self._tools_lock:
            if callback not in self._tools_changed_callbacks:
                self._tools_changed_callbacks.append(callback)

    def _notify_tools_changed(self) -> None:
        with self._tools_lock:
            callbacks = tuple(self._tools_changed_callbacks)
        for callback in callbacks:
            try:
                callback()
            except Exception as exc:  # noqa: BLE001
                print(f"[mcp] tool-refresh callback failed: {exc}")

    # ── watchdog (background reconnect loop) ──────────────────────────────
    async def _watchdog(self):
        """Periodically checks for disconnected/failed servers and reconnects them
        using exponential back-off. Runs until shutdown() is called."""
        while self._stop is not None and not self._stop.is_set():
            await asyncio.sleep(_WATCHDOG_INTERVAL_S)
            if self._stop is None or self._stop.is_set():
                break

            for name, cfg in self.servers_cfg.items():
                # Server is healthy if it has an active session
                if name in self.sessions:
                    continue
                # Skip if we haven't waited long enough since last failure
                next_retry = self._backoff.get(name, 0.0)
                if next_retry > time.monotonic():
                    continue

                print(f"[mcp] reconnecting '{name}'...")
                try:
                    await self._connect_one(name, cfg)
                    print(f"[mcp] '{name}' reconnected — {len([t for t in self.tools if t['server'] == name])} tools")
                except Exception as e:  # noqa: BLE001
                    leaf = _unwrap_exc(e)
                    # Exponential back-off: 2 → 4 → 8 → … → 64 s
                    delay = min(self._backoff.get(name, 2.0) * 2, _MAX_BACKOFF_S)
                    self._backoff[name] = time.monotonic() + delay
                    print(f"[mcp] '{name}' reconnect failed ({leaf}) — retry in {delay:.0f}s")

    def shutdown(self):
        if self._stop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)
        self._loop.call_soon_threadsafe(self._loop.stop)

    # ── calling ────────────────────────────────────────────────────────────
    def call(self, server: str, tool: str, args: dict | None, timeout: float = 120.0) -> str:
        session = self.sessions.get(server)
        if session is None:
            # Give a clear signal: is it permanently failed or just reconnecting?
            if server in self._errors:
                return f"mcp server '{server}' is not available: {self._errors[server]}"
            return f"mcp server '{server}' not connected"
        coro = session.call_tool(tool, args or {})
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            res = fut.result(timeout=timeout)
        except Exception as e:  # noqa: BLE001
            # Session may have died — remove it so watchdog will reconnect
            if self.sessions.get(server) is session:
                self.sessions.pop(server, None)
                self._remove_tools(server)
                self._backoff.setdefault(server, 0.0)   # reconnect ASAP
                print(f"[mcp] '{server}' session lost during call — scheduling reconnect")
            return f"mcp call {server}.{tool} failed: {e}"
        return self._render(res)

    @staticmethod
    def _render(res) -> str:
        parts = []
        for c in getattr(res, "content", []) or []:
            text = getattr(c, "text", None)
            parts.append(text if text is not None else str(c))
        out = "\n".join(parts).strip()
        if getattr(res, "isError", False):
            return f"[tool error] {out}"
        return out or "done."
