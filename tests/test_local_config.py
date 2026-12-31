"""config.local.yaml: your own settings on top of the shared config.yaml."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from friday import config  # noqa: E402


@pytest.fixture
def files(tmp_path, monkeypatch):
    base, local = tmp_path / "config.yaml", tmp_path / "config.local.yaml"
    base.write_text(
        "llm: {model: big, num_ctx: 16384}\n"
        "openers: [a, b]\n"
        "mcp: {servers: {time: {command: uvx}, docker: {enabled: false, command: uvx}}}\n")
    monkeypatch.setattr(config, "DEFAULT_CONFIG", base)
    monkeypatch.setattr(config, "LOCAL_CONFIG", local)
    return base, local


def test_without_a_local_file_nothing_changes(files):
    assert config.load().llm.model == "big"


def test_local_values_win_and_their_neighbours_stay(files):
    files[1].write_text("llm: {model: small}\nopeners: [c]\n"
                        "mcp: {servers: {docker: {enabled: true}}}\n")
    cfg = config.load()
    assert (cfg.llm.model, cfg.llm.num_ctx) == ("small", 16384)
    assert cfg.openers == ["c"]                      # lists are replaced, not joined
    assert cfg.mcp.servers.docker.enabled is True
    assert cfg.mcp.servers.docker.command == "uvx"
    assert cfg.mcp.servers.time.command == "uvx"


def test_an_empty_local_file_is_fine(files):
    files[1].write_text("# nothing yet\n")
    assert config.load().llm.model == "big"


def test_an_explicit_other_file_ignores_the_local_one(files, tmp_path):
    files[1].write_text("llm: {model: small}\n")
    other = tmp_path / "other.yaml"
    other.write_text("llm: {model: third}\n")
    assert config.load(other).llm.model == "third"


def test_docker_and_github_are_off_until_asked_for():
    import yaml
    servers = yaml.safe_load((ROOT / "backend" / "config.yaml").read_text())["mcp"]["servers"]
    assert servers["docker"]["enabled"] is False
    assert servers["github"]["enabled"] is False
