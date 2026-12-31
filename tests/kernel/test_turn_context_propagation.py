"""Regression tests for kernel TurnContext propagation.

Two bugs are pinned here:

1. Brain._kernel_context was only ever populated inside
   ConversationOrchestrator.process_turn. The desktop voice loop called
   Brain.respond() directly, so every tool call reached the kernel with an
   empty TurnContext — and the policy engine reads user_text off that context
   to recognise a spoken "yes". R2 tools became unapprovable by voice.

2. LegacyToolAdapter.set_current_user_text() overwrote ToolRegistry's
   current_user_text with the empty context value, erasing the good value that
   Brain.respond() had already set.
"""
from __future__ import annotations

import inspect

from friday_core.kernel.adapters.legacy_tools import LegacyToolAdapter
from friday_core.kernel.models import ExecutionStep, TurnContext
from friday_core.kernel.policy import PolicyEngine


class _FakeRegistry:
    """Minimal stand-in for ToolRegistry."""

    def __init__(self, user_text: str = ""):
        self.current_user_text = user_text

    def schemas(self):
        return []

    def call(self, name, arguments):
        return "ok"

    def get_risk_level(self, name):
        return "R2"


def test_adapter_never_clobbers_user_text_with_empty():
    registry = _FakeRegistry("yes, do it")
    adapter = LegacyToolAdapter(registry)

    adapter.set_current_user_text("")
    assert registry.current_user_text == "yes, do it"

    adapter.set_current_user_text(None)
    assert registry.current_user_text == "yes, do it"

    adapter.set_current_user_text("open spotify")
    assert registry.current_user_text == "open spotify"


def test_adapter_get_current_user_text_is_the_policy_fallback():
    adapter = LegacyToolAdapter(_FakeRegistry("go ahead"))
    assert adapter.get_current_user_text() == "go ahead"

    adapter_empty = LegacyToolAdapter(_FakeRegistry())
    assert adapter_empty.get_current_user_text() == ""


def test_r2_verbal_confirmation_allows_when_user_text_present():
    """With the context populated, a spoken 'yes' approves an R2 tool."""
    policy = PolicyEngine(cfg=None)
    step = ExecutionStep(tool="open_url", arguments={"url": "https://x.com"}, risk="R2")

    result = policy.check(step, user_text="yes, do it", source="pc")
    assert result.allowed, result.reason


def test_r2_without_user_text_is_not_auto_allowed():
    """The empty-context case must NOT silently pass — it needs approval."""
    policy = PolicyEngine(cfg=None)
    step = ExecutionStep(tool="open_url", arguments={"url": "https://x.com"}, risk="R2")

    result = policy.check(step, user_text="", source="pc")
    assert not result.allowed


def test_multi_word_confirmations_are_recognised():
    """Multi-word entries used to be compared token-by-token, so 'go ahead' and
    'do it' — the two most natural spoken confirmations — never matched."""
    from friday_core.kernel.policy import user_is_confirming

    for phrase in ("yes", "yes, do it", "go ahead", "do it", "go for it",
                   "sure", "okay", "yep!", "Yes.", "theek hai", "kar do"):
        assert user_is_confirming(phrase), f"{phrase!r} should confirm"


def test_negations_and_instructions_are_not_confirmations():
    from friday_core.kernel.policy import user_is_confirming

    for phrase in ("no", "no, don't do it", "cancel that", "stop", "nope",
                   "", "what does that do",
                   "please call shivam",   # an instruction, not consent
                   "open my browser and delete the logs"):
        assert not user_is_confirming(phrase), f"{phrase!r} must NOT confirm"


def test_registry_and_kernel_agree_on_confirmations():
    """The legacy ToolRegistry check and the kernel policy check must not drift."""
    import sys
    import pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "backend"))
    from friday.tools import ToolRegistry
    from friday_core.kernel.policy import user_is_confirming

    registry = ToolRegistry.__new__(ToolRegistry)  # no config needed for this method
    for phrase in ("yes", "go ahead", "do it", "no", "cancel that", "sure"):
        assert registry.is_user_confirming(phrase) == user_is_confirming(phrase)


def test_process_turn_accepts_the_desktop_caller_signature():
    """AK.handle_text / AK.tick pass these through; keep the contract stable."""
    from friday_core.orchestrator import ConversationOrchestrator

    params = inspect.signature(ConversationOrchestrator.process_turn).parameters
    for name in ("text", "source", "on_sentence", "speak",
                 "extra_system", "num_predict", "conversation_id"):
        assert name in params, f"process_turn lost the '{name}' parameter"


def test_assistant_routes_every_turn_through_the_orchestrator():
    """Guard against reintroducing a direct Brain call in the voice path."""
    import pathlib

    src = pathlib.Path(__file__).resolve().parents[2] / "backend" / "friday" / "assistant.py"
    body = src.read_text(encoding="utf-8")

    assert "self.brain.respond(" not in body, (
        "assistant.py calls Brain.respond directly — that skips the kernel "
        "TurnContext and FastPath. Route it through orchestrator.process_turn."
    )
    assert "self.brain.respond_streaming(" not in body, (
        "assistant.py calls Brain.respond_streaming directly — route it "
        "through orchestrator.process_turn."
    )
