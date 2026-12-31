"""Regression tests for a broader 'wrong tool / wrong pattern' audit pass.

Each test pins one concrete finding:

1. Habits._is_trace_successful used the same error-substring anti-pattern
   already fixed once in Brain — a successful tool result merely MENTIONING
   "error"/"failed" silently prevented that turn's tool sequence from ever
   being marked verified, so a genuinely useful habit could never surface as
   a hint.
2. Learner's curiosity queue had no locking — queue_topic() (called live)
   and next_topic() (drained by the background explore loop, its own
   thread) could race and clobber each other's read-modify-write.
3. Two independent, divergent text sanitizers (Brain._strip_for_tts and
   TurnOutput.make_speech_safe) did the same job with different robustness —
   the streaming path used the weaker one. Now unified onto one
   implementation.
4. backup.py's pg_restore success/failure heuristic checked the whole
   stderr blob for "error", so one unrelated "already exists" notice
   anywhere in the output could mask a real fatal error elsewhere in it.
5. Memory's Obsidian watchdog re-indexed (re-embedded) every file BAYMAX
   herself just wrote, a moment after the explicit call already indexed it —
   pure duplicate work, and a race between two threads doing it.
6. backend/friday/phone.py's PhoneHub — a SECOND, independent phone hub
   parallel to friday_core/phone_hub.py's FastAPIPhoneHub, discovered only
   during this audit — still read its token from the query string (the
   exact anti-pattern fixed on the FastAPI /ws endpoint earlier), AND an
   earlier config.yaml edit that blanked the committed token accidentally
   disabled authentication on it entirely, since friday.config.load() never
   merges in the PHONE_HUB_TOKEN environment variable on its own.
"""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))
sys.path.append(str(ROOT_DIR))


# ── Habits: error-substring false positive ─────────────────────────────────

def test_habits_does_not_flag_a_successful_result_that_mentions_error():
    from friday.habits import Habits

    trace = [{"name": "web_search", "args": {"query": "python"},
              "result": 'Top hits: "10 common errors in python", "why builds failed"'}]
    assert Habits._is_trace_successful(trace) is True


def test_habits_still_flags_a_genuine_tool_failure():
    from friday.habits import Habits

    trace = [{"name": "open_url", "args": {}, "result": "Error: blocked by policy"}]
    assert Habits._is_trace_successful(trace) is False


def test_habits_flags_dict_results_with_an_explicit_error_key():
    from friday.habits import Habits

    trace = [{"name": "run_shell", "args": {}, "result": {"exit_code": 0, "error": "boom"}}]
    assert Habits._is_trace_successful(trace) is False


def test_habits_delegates_to_the_same_classifier_brain_uses():
    """Guard against the two classifiers drifting apart again."""
    from friday.brain import Brain
    from friday.habits import Habits

    src = (ROOT_DIR / "backend" / "friday" / "habits.py").read_text(encoding="utf-8")
    assert "Brain._looks_like_tool_error" in src


# ── Learner: curiosity-queue race condition ────────────────────────────────

def test_learner_has_a_lock_guarding_the_queue(tmp_path):
    from friday.learner import Learner

    cfg = MagicMock()
    cfg._root = str(tmp_path / "backend")  # keeps "../knowledge" inside tmp_path, unique per test
    cfg.llm.host = "http://localhost:11434"
    cfg.llm.model = "stub"
    learner = Learner(cfg)
    assert isinstance(learner._lock, type(threading.Lock()))


def test_learner_queue_topic_survives_concurrent_callers(tmp_path):
    """Without the lock, concurrent read-modify-writes can drop an entry."""
    from friday.learner import Learner

    cfg = MagicMock()
    cfg._root = str(tmp_path / "backend")  # keeps "../knowledge" inside tmp_path, unique per test
    cfg.llm.host = "http://localhost:11434"
    cfg.llm.model = "stub"
    learner = Learner(cfg)

    topics = [f"topic-{i}" for i in range(20)]
    threads = [threading.Thread(target=learner.queue_topic, args=(t,)) for t in topics]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    saved = learner._load_q()
    assert sorted(saved) == sorted(topics), (
        f"expected all {len(topics)} topics, got {len(saved)} — a race dropped some"
    )


def test_learner_save_is_atomic_write_then_rename(tmp_path):
    from friday.learner import Learner

    cfg = MagicMock()
    cfg._root = str(tmp_path / "backend")  # keeps "../knowledge" inside tmp_path, unique per test
    cfg.llm.host = "http://localhost:11434"
    cfg.llm.model = "stub"
    learner = Learner(cfg)

    learner.queue_topic("atomic write test")
    assert not learner.queue_path.with_suffix(".json.tmp").exists(), (
        "temp file was left behind — os.replace() should have consumed it"
    )
    assert json.loads(learner.queue_path.read_text()) == ["atomic write test"]


# ── One sanitizer, not two divergent ones ───────────────────────────────────

def test_strip_for_tts_delegates_to_turn_output_make_speech_safe():
    src = (ROOT_DIR / "backend" / "friday" / "brain.py").read_text(encoding="utf-8")
    # Up to the next method definition at the same indent level, not just the
    # next blank line — the docstring itself contains blank lines.
    after_def = src.split("def _strip_for_tts(text: str) -> str:", 1)[1]
    body = after_def.split("\n    def ", 1)[0]
    assert "TurnOutput.make_speech_safe" in body
    # The old duplicated, weaker regex-based JSON stripper must be gone.
    assert "_BARE_JSON" not in src
    assert "_MD_HEADER" not in src


@pytest.mark.parametrize("text", [
    'here you go: {"tool": "run_shell", "arguments": {"command": "rm -rf /"}} all done',
    "**bold** and _italic_ and [a link](http://x.com)",
    "```python\nprint('hi')\n```\nplain text after",
    '{"role": "assistant", "content": {"nested": {"tool": "x"}}} trailing words',
])
def test_strip_for_tts_and_make_speech_safe_agree(text):
    """The two paths (streaming per-sentence vs. final full-reply) must
    sanitize identically now that one delegates to the other."""
    from friday.brain import Brain
    from friday_core.turn import TurnOutput

    assert Brain._strip_for_tts(text) == TurnOutput.make_speech_safe(text)


# ── backup.py: line-anchored pg_restore error detection ────────────────────

def test_pg_restore_success_with_unrelated_already_exists_notice():
    from friday.backup import _pg_restore_had_a_real_error

    stderr = (
        "pg_restore: error: could not execute query: ERROR:  relation \"x\" already exists\n"
        "pg_restore: warning: errors ignored on restore: 1\n"
    )
    assert _pg_restore_had_a_real_error(stderr) is False


def test_pg_restore_detects_a_real_error_even_alongside_a_harmless_one():
    """The old whole-blob check could mask a genuine fatal error if an
    unrelated 'already exists' line appeared anywhere in the same output."""
    from friday.backup import _pg_restore_had_a_real_error

    stderr = (
        "pg_restore: error: relation \"x\" already exists\n"
        "pg_restore: error: could not connect to database: connection refused\n"
    )
    assert _pg_restore_had_a_real_error(stderr) is True


def test_pg_restore_clean_output_is_not_an_error():
    from friday.backup import _pg_restore_had_a_real_error

    assert _pg_restore_had_a_real_error("") is False
    assert _pg_restore_had_a_real_error("pg_restore: restoring data\n") is False


# ── Memory: watchdog does not re-index BAYMAX's own writes ─────────────────

def test_memory_marks_and_recognizes_a_recent_self_write(tmp_path, monkeypatch):
    import chromadb

    cfg = MagicMock()
    cfg._root = str(tmp_path)
    cfg.memory.obsidian_vault = str(tmp_path / "vault")
    cfg.memory.notes_subfolder = "baymax-memories"
    cfg.memory.chroma_path = str(tmp_path / "chroma")
    cfg.memory.recall_k = 4

    monkeypatch.setattr("friday.memory.Memory._start_watchdog", lambda self: None)
    from friday.memory import Memory
    mem = Memory(cfg)

    path = mem.vault / "notes" / "test.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("hello", encoding="utf-8")

    assert mem._is_recent_self_write(str(path)) is False
    mem._mark_self_write(path)
    assert mem._is_recent_self_write(str(path)) is True


def test_memory_self_write_marker_expires(tmp_path, monkeypatch):
    monkeypatch.setattr("friday.memory.Memory._start_watchdog", lambda self: None)
    monkeypatch.setattr("friday.memory._SELF_WRITE_WINDOW_S", 0.05)
    from friday.memory import Memory

    cfg = MagicMock()
    cfg._root = str(tmp_path)
    cfg.memory.obsidian_vault = str(tmp_path / "vault")
    cfg.memory.notes_subfolder = "baymax-memories"
    cfg.memory.chroma_path = str(tmp_path / "chroma")
    cfg.memory.recall_k = 4
    mem = Memory(cfg)

    path = mem.vault / "notes" / "test.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("hello", encoding="utf-8")

    mem._mark_self_write(path)
    assert mem._is_recent_self_write(str(path)) is True
    time.sleep(0.1)
    assert mem._is_recent_self_write(str(path)) is False


def test_remember_and_journal_mark_self_writes(tmp_path, monkeypatch):
    """End-to-end: the actual write paths that used to double-trigger indexing
    must call _mark_self_write."""
    src = (ROOT_DIR / "backend" / "friday" / "memory.py").read_text(encoding="utf-8")
    remember_body = src.split("def remember(", 1)[1].split("\n    def ", 1)[0]
    journal_body = src.split("def journal(", 1)[1].split("\n    def ", 1)[0]
    assert "_mark_self_write" in remember_body
    assert "_mark_self_write" in journal_body


# ── PhoneHub: the second, previously-unaudited phone hub ──────────────────

def test_phonehub_falls_back_to_the_env_token_when_yaml_is_blank(monkeypatch):
    """A blank config.yaml phone.token (it's committed to git, so it must
    stay blank) must not silently disable authentication — it has to pick up
    PHONE_HUB_TOKEN from the environment instead."""
    from friday.phone import PhoneHub
    from friday_core.config import settings as core_settings

    monkeypatch.setattr(core_settings.phone, "token", "a-strong-env-token-xyz")
    cfg = MagicMock()
    cfg.phone.token = ""
    cfg.phone.host = "0.0.0.0"
    cfg.phone.port = 8765

    hub = PhoneHub(cfg)
    assert hub.token == "a-strong-env-token-xyz"
    assert hub._weak_token is False


def test_phonehub_refuses_everyone_when_no_token_is_configured_anywhere(monkeypatch):
    """This was the actual regression: blank yaml + no code path reading the
    env var meant self.token ended up None, and `if self.token and ...`
    skipped the auth check entirely — accepting any connection."""
    from friday.phone import PhoneHub
    from friday_core.config import settings as core_settings

    monkeypatch.setattr(core_settings.phone, "token", "")
    cfg = MagicMock()
    cfg.phone.token = ""
    cfg.phone.host = "0.0.0.0"
    cfg.phone.port = 8765

    hub = PhoneHub(cfg)
    assert hub.token is None

    class FakeWS:
        class request:
            headers = {"Sec-WebSocket-Protocol": "friday-auth-anything-at-all"}

        closed_with = None

        async def close(self, code, reason):
            self.closed_with = (code, reason)

    import asyncio
    ws = FakeWS()
    asyncio.run(hub._handler(ws))
    assert ws.closed_with is not None
    assert ws.closed_with[0] == 1008


def test_phonehub_refuses_a_shipped_default_token(monkeypatch):
    from friday.phone import PhoneHub
    from friday_core.config import settings as core_settings

    monkeypatch.setattr(core_settings.phone, "token", "friday")
    cfg = MagicMock()
    cfg.phone.token = ""
    cfg.phone.host = "0.0.0.0"
    cfg.phone.port = 8765

    hub = PhoneHub(cfg)
    assert hub._weak_token is True


def test_phonehub_no_longer_reads_the_token_from_the_query_string():
    src = (ROOT_DIR / "backend" / "friday" / "phone.py").read_text(encoding="utf-8")
    assert "parse_qs" not in src
    assert "urlparse" not in src
    assert "Sec-WebSocket-Protocol" in src


def test_phonehub_accepts_the_correct_token_via_subprotocol(monkeypatch):
    from friday.phone import PhoneHub
    from friday_core.config import settings as core_settings

    monkeypatch.setattr(core_settings.phone, "token", "")
    cfg = MagicMock()
    cfg.phone.token = "a-strong-token-123"
    cfg.phone.host = "0.0.0.0"
    cfg.phone.port = 8765

    hub = PhoneHub(cfg)
    assert hub.token == "a-strong-token-123"

    class FakeWS:
        class request:
            headers = {"Sec-WebSocket-Protocol": "friday-auth-a-strong-token-123"}

        connected_ok = False

        def __aiter__(self):
            return self

        async def __anext__(self):
            raise StopAsyncIteration

        async def close(self, code, reason):
            raise AssertionError(f"should not have closed: {code} {reason}")

    import asyncio
    ws = FakeWS()
    asyncio.run(hub._handler(ws))
    assert hub.connected is False   # loop exits immediately (no messages), then resets
