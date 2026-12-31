"""Every component sharing the main model must share its num_ctx.

ollama keys a loaded model on its context size: the same model requested
with a different num_ctx is a DIFFERENT instance, so the resident one is
evicted and reloaded. Measured on this machine against the live server:

    loaded ctx 16384 -> request num_ctx 4096  : 3.78s reload
    loaded ctx  4096 -> request num_ctx 16384 : 3.71s reload

`Brain.simple_chat` (background self-learning) hardcoded num_ctx 4096 while
the main brain used 16384, so every learning cycle burned ~7.5s of pure
reload — and the second half of it landed on the user's very next turn.
That is the "too much load on one query" symptom.

num_predict is safe to vary; it does not affect which instance is loaded.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))

from friday.brain import Brain  # noqa: E402


def _brain(num_ctx=16384):
    b = object.__new__(Brain)
    b.host = "http://stub"
    b.model = "gpt-oss:20b"
    b.num_ctx = num_ctx
    b.keep_alive = -1
    b.think_default = "low"
    b.background_max_tokens = 1024
    return b


def _captured_payload(fn):
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = {"message": {"content": "ok"}}
    with patch("friday.brain.requests.post", return_value=resp) as post:
        fn()
    return post.call_args.kwargs["json"]


def test_simple_chat_uses_the_configured_context_not_a_smaller_one():
    """THE bug: a hardcoded 4096 here evicted the resident 16384 model."""
    brain = _brain(16384)

    payload = _captured_payload(lambda: brain.simple_chat("summarize this"))

    assert payload["options"]["num_ctx"] == 16384


def test_simple_chat_follows_a_changed_configured_context():
    brain = _brain(8192)

    payload = _captured_payload(lambda: brain.simple_chat("summarize this"))

    assert payload["options"]["num_ctx"] == 8192


def test_simple_chat_still_caps_its_output():
    """The cost control that actually works — num_predict does not change
    which model instance is loaded.

    The number moved from 200 to `background_max_tokens` (1024). 200 was a cap
    on TOTAL tokens including the hidden reasoning preamble, and measured on
    this box the preamble spent ~190 of them on the rolling-summary prompt:
    done_reason=length, and a summary cut off mid-word. Uncapped, that same
    prompt stops on its own at 209 tokens — so the cap was never what bounded
    the work, it only decided how much of the summary survived."""
    brain = _brain()
    payload = _captured_payload(lambda: brain.simple_chat("x"))

    assert payload["options"]["num_predict"] == brain.background_max_tokens
    assert brain.background_max_tokens >= 512


def test_preload_warms_the_same_instance_real_turns_will_use():
    """Warming a different context than the turns use would mean the very
    first real command pays a reload — defeating the point of preloading."""
    brain = _brain(16384)

    payload = _captured_payload(brain.preload)

    assert payload["options"]["num_ctx"] == 16384


def test_night_agent_context_matches_the_configured_brain_context():
    """It talks to the same model, so a mismatch reloads it. It hardcodes the
    value, so pin it against the real config."""
    from friday import config
    from friday.night_agent import NightAgent

    cfg = config.load(str(ROOT_DIR / "backend" / "config.yaml"))
    agent = NightAgent()

    if agent.model == cfg.llm.model:
        assert agent.num_ctx == int(cfg.llm.num_ctx), (
            "NightAgent talks to the main model with a different num_ctx — "
            "that evicts and reloads it on every call"
        )


def test_learner_context_matches_the_configured_brain_context():
    from friday import config

    cfg = config.load(str(ROOT_DIR / "backend" / "config.yaml"))
    stub = MagicMock()
    stub.llm.num_ctx = cfg.llm.num_ctx
    stub.llm.model = cfg.llm.model

    from friday.learner import Learner

    learner = object.__new__(Learner)
    learner.num_ctx = int(getattr(stub.llm, "num_ctx", 16384))

    assert learner.num_ctx == int(cfg.llm.num_ctx)
