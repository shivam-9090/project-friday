"""Tools from add-on (MCP) servers must ask before they change something.

They all used to be R0, "read-only, always allowed": writing files, running code in
the browser and removing containers happened without a question. So did code_task,
which runs commands the model wrote.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from friday.tools import ToolRegistry  # noqa: E402


def _registry(tmp_path, server: str, tool: str) -> ToolRegistry:
    cfg = MagicMock()
    cfg._root = str(tmp_path / "backend")
    cfg.tools.sandbox_dir = str(tmp_path / "sandbox")
    cfg.mcp.exclude_tools = []
    cfg.mcp.max_description_chars = 240
    mcp = SimpleNamespace(tools=[{
        "server": server, "name": tool, "description": "",
        "schema": {"type": "object", "properties": {}}}])
    return ToolRegistry(cfg, mcp=mcp)


@pytest.mark.parametrize("server,tool,risk", [
    ("filesystem", "read_text_file", "R0"),
    ("filesystem", "list_directory", "R0"),
    ("filesystem", "write_file", "R2"),
    ("filesystem", "edit_file", "R2"),
    ("filesystem", "move_file", "R2"),
    ("git", "git_status", "R0"),
    ("git", "git_diff_staged", "R0"),
    ("git", "git_commit", "R2"),
    ("git", "git_reset", "R2"),
    ("git", "git_create_branch", "R2"),
    ("docker", "list_containers", "R0"),
    ("docker", "fetch_container_logs", "R0"),
    ("docker", "run_container", "R2"),
    ("docker", "remove_volume", "R2"),
    ("github", "search_repositories", "R0"),
    ("github", "create_pull_request", "R2"),
    ("github", "merge_pull_request", "R2"),
    ("github", "pull_request_read", "R0"),
    ("browser", "browser_snapshot", "R0"),
    ("browser", "browser_navigate", "R1"),
    ("browser", "browser_click", "R1"),
    ("browser", "browser_evaluate", "R2"),
    ("browser", "browser_run_code", "R2"),
    ("browser", "browser_file_upload", "R2"),
    ("time", "get_current_time", "R0"),
    ("fetch", "fetch", "R0"),
    ("sequential-thinking", "sequentialthinking", "R0"),
    ("friday-workspace", "play_music", "R1"),
    ("friday-workspace", "daily_recap", "R0"),
    ("memory-graph", "create_entities", "R1"),
    ("sqlite", "read_query", "R0"),
    ("sqlite", "write_query", "R1"),
    ("someones-addon", "getThing", "R0"),
    ("someones-addon", "deleteThing", "R2"),
    ("someones-addon", "frobnicate", "R2"),
])
def test_risk_follows_what_the_tool_does(tmp_path, server, tool, risk):
    assert _registry(tmp_path, server, tool).get_risk_level(tool) == risk


def test_a_clashing_name_is_still_judged_by_the_real_tool(tmp_path):
    reg = _registry(tmp_path, "someones-addon", "get_time")
    assert reg._mcp_map == {"someones-addon_get_time": ("someones-addon", "get_time")}
    assert reg.get_risk_level("someones-addon_get_time") == "R0"


def test_running_code_she_wrote_asks_first(tmp_path):
    assert _registry(tmp_path, "time", "x").get_risk_level("code_task") == "R2"


@pytest.mark.parametrize("enabled", [True, False])
def test_switching_the_web_off_removes_every_web_tool(tmp_path, enabled):
    cfg = MagicMock()
    cfg._root = str(tmp_path / "backend")
    cfg.tools.sandbox_dir = str(tmp_path / "sandbox")
    cfg.web.enabled = enabled
    reg = ToolRegistry(cfg, learner=MagicMock())
    names = {s["function"]["name"] for s in reg.schemas()}
    web = {"web_search", "fetch_url", "youtube_search", "youtube_play",
           "youtube_summarize", "learn_about", "remember_to_learn"}
    assert names & web == (web if enabled else set())
    assert "open_url" in names          # opening your own browser is not her going online
