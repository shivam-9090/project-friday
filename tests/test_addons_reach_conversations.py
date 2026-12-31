"""Conversations run in the API process, so the add-ons must be connected there.

They used to be connected only in the desktop process. Boot printed "exposed 87
mcp tools to the brain" while every real turn went to a brain that had none.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "backend"))

import apps.api.main as api_module  # noqa: E402
import friday.mcp_client as mcp_client  # noqa: E402
import friday_core.orchestrator as orchestrator_module  # noqa: E402


def test_the_api_gives_its_brain_the_add_ons(monkeypatch):
    seen, events = {}, []

    class FakeManager:
        def start_in_background(self):
            events.append("started")

        def shutdown(self):
            events.append("stopped")

    class FakeOrchestrator:
        def __init__(self, *, phone, cfg=None, mcp=None):
            seen["mcp"] = mcp

        async def aclose(self):
            pass

    async def no_db():
        pass

    manager = FakeManager()
    monkeypatch.setenv("FRIDAY_MCP", "on")
    monkeypatch.setattr(mcp_client, "build_manager", lambda cfg: manager)
    monkeypatch.setattr(api_module, "init_db", no_db)
    monkeypatch.setattr(orchestrator_module, "ConversationOrchestrator", FakeOrchestrator)

    async def run():
        async with api_module.lifespan(api_module.app):
            assert seen["mcp"] is manager
            assert events == ["started"]
        assert events == ["started", "stopped"]

    asyncio.run(run())


def test_only_light_add_ons_start_switched_on():
    servers = yaml.safe_load((ROOT / "backend" / "config.yaml").read_text())["mcp"]["servers"]
    on = {name for name, s in servers.items() if s.get("enabled", True)}
    assert on == {"friday-workspace", "fetch", "weather", "calculator"}
