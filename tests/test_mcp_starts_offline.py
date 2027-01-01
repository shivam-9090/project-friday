"""Without internet, add-on servers start from the copy that is already on the PC."""
from __future__ import annotations

import asyncio

import pytest
from friday.mcp_client import _from_saved_copy


def test_uvx_and_npx_have_a_saved_copy():
    cfg = {"command": "uvx", "args": ["mcp-server-fetch"], "timeout": 30}
    assert _from_saved_copy(cfg) == {"command": "uvx", "args": ["--offline", "mcp-server-fetch"], "timeout": 30}
    assert cfg["args"] == ["mcp-server-fetch"], "the settings themselves stay as they are"
    assert _from_saved_copy({"command": "npx", "args": ["-y", "x"]})["args"] == ["--offline", "-y", "x"]


def test_nothing_else_is_tried_twice():
    assert _from_saved_copy({"command": "docker", "args": ["run"]}) is None
    assert _from_saved_copy({"command": "uvx", "args": ["--offline", "x"]}) is None


@pytest.mark.parametrize("command, tries", [("uvx", 2), ("docker", 1)])
def test_a_failed_start_is_repeated_from_the_saved_copy(command, tries):
    from friday import mcp_client

    client_type = next(c for c in vars(mcp_client).values()
                       if isinstance(c, type) and hasattr(c, "_connect_one"))
    client, seen = client_type.__new__(client_type), []

    async def start(name, cfg):
        seen.append(cfg["args"])
        if "--offline" not in cfg["args"]:
            raise ConnectionError("no internet")

    client._start_server = start
    run = client._connect_one("weather", {"command": command, "args": ["x"]})
    if tries == 1:
        with pytest.raises(ConnectionError):
            asyncio.run(run)
    else:
        asyncio.run(run)
    assert len(seen) == tries
