"""One missing runtime is one fact, not five failures.

The boot log said:

    [mcp] connected=[...] failed=['browser', 'context7', 'filesystem',
                                  'memory-graph', 'sequential-thinking']

Five servers, five names, no reason. Read that way it looks like MCP is
broken. The actual cause is that Node.js is not installed on this machine and
every one of those five is launched with `npx` — one fact, and a one-line fix.

Nothing in the underlying errors says so: they are five different
FileNotFoundErrors naming five different npm packages, and none of them
contains the word "node". Grouping by the LAUNCHER is what turns five alarms
into one sentence.

This is the same class of problem Phase 0 exists for — a failure that is
visible but not explained costs more than one that is loud.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from friday.mcp_client import MCPManager  # noqa: E402


def _manager(servers: dict, errors: dict) -> MCPManager:
    manager = object.__new__(MCPManager)
    manager.servers_cfg = servers
    manager._errors = errors
    return manager


NPX_FIVE = {
    name: {"command": "npx", "args": ["-y", f"@x/{name}"]}
    for name in ("browser", "context7", "filesystem", "memory-graph",
                 "sequential-thinking")
}


def test_five_npx_failures_are_reported_as_one_missing_runtime():
    manager = _manager(NPX_FIVE, {
        name: FileNotFoundError(2, "No such file or directory", "npx")
        for name in NPX_FIVE})

    lines = manager.explain_failures()

    assert len(lines) == 1
    assert "5 server(s) need `npx`" in lines[0]


def test_the_advice_names_the_runtime_not_the_binary():
    """"npx: not found" sends people looking for npx, which is not a thing you
    install."""
    manager = _manager(NPX_FIVE, {
        name: FileNotFoundError(2, "No such file or directory", "npx")
        for name in NPX_FIVE})

    assert "install Node.js" in manager.explain_failures()[0]


def test_every_affected_server_is_named():
    """Grouping must not hide WHICH capabilities are gone. Losing `filesystem`
    and `sequential-thinking` matters differently from losing `browser`."""
    manager = _manager(NPX_FIVE, {
        name: FileNotFoundError("npx") for name in NPX_FIVE})

    line = manager.explain_failures()[0]

    for name in NPX_FIVE:
        assert name in line


def test_two_missing_runtimes_are_two_lines():
    servers = dict(NPX_FIVE)
    servers["sqlite"] = {"command": "uvx", "args": []}
    manager = _manager(servers, {
        **{name: FileNotFoundError("npx") for name in NPX_FIVE},
        "sqlite": FileNotFoundError("uvx")})

    lines = manager.explain_failures()

    assert len(lines) == 2
    assert any("uv" in line for line in lines)


def test_a_real_crash_is_reported_on_its_own():
    """A server that started and then failed is a different problem from one
    that could not start, and merging them would hide it."""
    manager = _manager(
        {"github": {"command": "docker"}},
        {"github": RuntimeError("authentication failed")})

    lines = manager.explain_failures()

    assert lines == ["github: RuntimeError: authentication failed"]


def test_a_crash_and_a_missing_runtime_are_both_reported():
    servers = dict(NPX_FIVE)
    servers["github"] = {"command": "docker"}
    manager = _manager(servers, {
        **{name: FileNotFoundError("npx") for name in NPX_FIVE},
        "github": RuntimeError("authentication failed")})

    lines = manager.explain_failures()

    assert len(lines) == 2


def test_a_healthy_startup_says_nothing():
    """Silence when there is nothing wrong. A diagnostic that always prints is
    one people stop reading."""
    assert _manager(NPX_FIVE, {}).explain_failures() == []


def test_an_unknown_launcher_still_produces_a_useful_line():
    manager = _manager({"weird": {"command": "frobnicate"}},
                       {"weird": FileNotFoundError("frobnicate")})

    line = manager.explain_failures()[0]

    assert "frobnicate" in line
    assert "weird" in line


def test_an_error_that_only_reads_like_a_missing_file_is_still_grouped():
    """Not every launcher failure arrives as FileNotFoundError — some come
    back as an OSError with the same text."""
    manager = _manager({"a": {"command": "npx"}},
                       {"a": OSError("No such file or directory: 'npx'")})

    assert "need `npx`" in manager.explain_failures()[0]


def test_a_server_with_no_config_does_not_crash_the_explanation():
    """The explanation must never be the thing that breaks boot."""
    manager = _manager({}, {"ghost": FileNotFoundError("npx")})

    assert manager.explain_failures()


def test_the_explanation_is_printed_at_startup():
    source = (ROOT / "backend" / "friday" / "mcp_client.py").read_text()
    body = source[source.index("def start(self"):]
    body = body[:body.index("\n    def ", 10)]

    assert "explain_failures()" in body
    assert body.index("failed={bad") < body.index("explain_failures()")
