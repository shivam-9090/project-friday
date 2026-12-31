"""Real end-to-end smoke tests — no mocks on the LLM, kernel, or database.

Everything else in this suite verifies the code is correct in isolation
(mocked Ollama, mocked tools, mocked DB). None of it proves the ASSEMBLED
system actually works — that Ollama really answers, that the kernel really
compiles/policies/executes a step against a REAL Postgres, that a TurnOutput
comes out the other end. This file is that missing rung.

OPT-IN ONLY. This loads a real model onto the GPU, which is a shared,
often-scarce resource this machine also uses for OTHER projects (fine-tuning,
etc.) — a plain `pytest tests/` must NEVER touch the GPU or Ollama as a side
effect of someone just running the regular suite. These tests only run when
explicitly requested:

    FRIDAY_RUN_LIVE_GPU_TESTS=1 pytest tests/test_live_e2e_smoke.py

Even the "is Ollama reachable" probe itself is skipped unless that variable
is set, so importing/collecting this file does zero network or GPU activity
by default.

This does NOT reach voice/audio hardware (no mic/speaker in this
environment) — that gap is real and this file doesn't close it. What it does
close is "does a message that goes in the front door come out the other end
as a real reply, using the real kernel and the real database" — but only when
you've said the GPU is free to use for it.
"""
from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

import pytest
import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))
sys.path.append(str(ROOT_DIR))

OLLAMA_HOST = "http://localhost:11434"

_OPTED_IN = os.getenv("FRIDAY_RUN_LIVE_GPU_TESTS", "").strip().lower() in ("1", "true", "yes")


def _ollama_reachable() -> tuple[bool, str | None]:
    if not _OPTED_IN:
        # Do not even probe the network unless explicitly asked to — this
        # keeps a plain `pytest tests/` from touching Ollama/the GPU at all.
        return False, None
    try:
        r = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=2)
        r.raise_for_status()
        models = [m["name"] for m in r.json().get("models", [])]
        return (True, models[0]) if models else (False, None)
    except Exception:  # noqa: BLE001
        return False, None


_OLLAMA_UP, _FIRST_MODEL = _ollama_reachable()

skip_no_ollama = pytest.mark.skipif(
    not _OLLAMA_UP,
    reason=(
        "opt-in only — set FRIDAY_RUN_LIVE_GPU_TESTS=1 when the GPU is free "
        "to test against a live Ollama instance"
    ),
)


def _minimal_cfg(model: str, isolated_dir: Path):
    """A real (not mocked) config object pointed at whatever model is
    actually pulled — the point is exercising real infra, not asserting on
    any particular model's exact wording.

    Postgres/Redis/Ollama stay real (that's the point of this file) — but
    every FILE-based store (habits' and memory's ChromaDB, skills, the coder
    sandbox) is redirected into `isolated_dir`. Habits/Skills/Coder are
    constructed UNCONDITIONALLY by ConversationOrchestrator (no .enabled
    guard), and Brain._learn_async runs in a background thread after every
    turn — so without this, a live-model test can silently write real turns
    into the user's actual second-brain / habit-learning store. (Verified
    this doesn't currently happen for the specific prompts below, but a
    model-dependent test that relies on "the model happened not to trigger
    it" is exactly the kind of fragile thing worth not shipping.)
    """
    from friday import config as friday_config

    cfg = friday_config.load()
    cfg.llm.model = model
    cfg.llm.think = False
    cfg.llm.stream_speech = False
    cfg.memory.enabled = False
    cfg.memory.chroma_path = str(isolated_dir / "chroma")       # shared by Habits too
    cfg.persona.enabled = False
    cfg.persona.dir = str(isolated_dir / "persona")
    cfg.chief.enabled = False
    cfg.chief.dir = str(isolated_dir / "agenda")
    cfg.skills.dir = str(isolated_dir / "skills")
    cfg.tools.sandbox_dir = str(isolated_dir / "sandbox")       # Coder's base dir
    cfg.mcp.enabled = False
    cfg.vision.enabled = False
    cfg.phone.enabled = False
    cfg.exploration.enabled = False
    cfg.proactive.enabled = False
    cfg.self_improve.enabled = False
    return cfg


@skip_no_ollama
def test_live_ollama_full_turn_produces_a_real_reply(tmp_path):
    """The whole path a real user message takes: orchestrator -> kernel
    TurnContext -> FastPath check -> Brain -> real Ollama -> TurnOutput.
    No mocks anywhere in this chain.
    """
    from friday_core.orchestrator import ConversationOrchestrator

    cfg = _minimal_cfg(_FIRST_MODEL, tmp_path)
    orch = ConversationOrchestrator(cfg=cfg)

    out = orch.process_turn(
        "Reply with only the single word: pong",
        source="pc",
        speak=False,
    )

    assert out.speech_text.strip(), "a live model turn produced an empty reply"
    assert out.display_text.strip()
    # Sanitization must have actually run on real model output — no raw
    # tool-call JSON or thinking-block artifacts should ever reach this far.
    for leak in ("<think>", "<tool_call>", '"arguments"'):
        assert leak not in out.speech_text


@skip_no_ollama
def test_live_kernel_executes_a_real_tool_call_against_real_postgres(tmp_path):
    """Bypasses the model's own (variable, model-dependent) tool-selection
    reliability and calls the kernel directly — this is the part of the
    system that's actually new/risky (the enforce-mode execution path,
    R0 fast-path, ExecutionRun bookkeeping), and it must work against a REAL
    database connection, not run_db_sync mocked away.
    """
    from friday.tools import ToolRegistry
    from friday_core.kernel.runtime import ExecutionKernel
    from friday_core.kernel.models import TurnContext

    cfg = _minimal_cfg(_FIRST_MODEL, tmp_path)
    tools = ToolRegistry(cfg)
    kernel = ExecutionKernel(tools=tools, cfg=cfg)
    assert kernel.mode in ("shadow", "enforce")

    ctx = TurnContext(source="pc", user_text="what time is it", conversation_id=None)
    result = kernel.execute_tool_sync(tool="get_time", arguments={}, context=ctx)

    assert result and "unknown tool" not in result.lower()
    assert "error" not in result.lower()[:20]  # a real timestamp string, not an error prefix


@skip_no_ollama
def test_live_kernel_r2_tool_needs_approval_without_verbal_confirmation(tmp_path):
    """The actual safety property that matters: without the user having said
    'yes', an R2 (side-effecting) tool must come back needing approval —
    verified against the REAL policy engine and REAL DB-backed confirmation
    record, not a mock."""
    from friday.tools import ToolRegistry
    from friday_core.kernel.runtime import ExecutionKernel
    from friday_core.kernel.models import TurnContext

    cfg = _minimal_cfg(_FIRST_MODEL, tmp_path)
    tools = ToolRegistry(cfg)
    kernel = ExecutionKernel(tools=tools, cfg=cfg)

    ctx = TurnContext(source="pc", user_text="open spotify", conversation_id=None)
    result = kernel.execute_tool_sync(
        tool="open_app", arguments={"name": "spotify"}, context=ctx
    )
    assert "confirmation" in result.lower() or "REQUIRES_CONFIRMATION" in result
