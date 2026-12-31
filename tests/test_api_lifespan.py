from __future__ import annotations

import asyncio

import apps.api.main as api_module
import friday_core.orchestrator as orchestrator_module
import friday_core.phone_hub as phone_hub_module


def test_lifespan_initializes_shared_runtime_and_cleans_it_up(monkeypatch):
    events: list[object] = []

    async def fake_init_db():
        events.append("database")

    class FakePhoneHub:
        def __init__(self):
            events.append("phone_hub")

    class FakeOrchestrator:
        def __init__(self, *, phone, cfg=None, mcp=None):
            self.phone = phone
            events.append(("orchestrator", phone))

        async def aclose(self):
            events.append("orchestrator_closed")

    monkeypatch.setattr(api_module, "init_db", fake_init_db)
    monkeypatch.setattr(phone_hub_module, "FastAPIPhoneHub", FakePhoneHub)
    monkeypatch.setattr(orchestrator_module, "ConversationOrchestrator", FakeOrchestrator)

    async def exercise():
        assert api_module.orchestrator is None
        assert api_module.phone_hub is None

        async with api_module.lifespan(api_module.app):
            assert isinstance(api_module.phone_hub, FakePhoneHub)
            # P1.1.3: the global is now the authoritative ConversationRuntime
            # wrapping the orchestrator, so every transport in this process
            # shares one brain. Orchestrator attributes still resolve through
            # it, which is what keeps existing call sites working.
            from friday_core.realtime.runtime import ConversationRuntime, runtime

            assert isinstance(api_module.orchestrator, ConversationRuntime)
            assert isinstance(api_module.orchestrator._orchestrator, FakeOrchestrator)
            assert api_module.orchestrator.phone is api_module.phone_hub
            assert runtime() is api_module.orchestrator
            assert events == [
                "database",
                "phone_hub",
                ("orchestrator", api_module.phone_hub),
            ]

        assert api_module.orchestrator is None
        assert api_module.phone_hub is None
        assert events[-1] == "orchestrator_closed"
        # The process-global runtime must go too, or a second lifespan would
        # attach to an orchestrator that has already been closed.
        from friday_core.realtime.runtime import runtime as shared_runtime

        assert shared_runtime() is None

    asyncio.run(exercise())
