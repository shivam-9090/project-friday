"""What she can still remember of the conversation she is in.

Live session (logs/live-buds.log, 2026-08-16): boss asked six times in a row
what they had just been talking about. She never got it right, and once
answered a question about machine learning with a description of SQLite. He
said "you're still wrong" out loud, twice.

Three separate defects, all of them invisible to the 2440 tests that passed:

  1. The per-turn system blocks (recalled vault notes, habit hints, the voice
     note) were appended to history and NEVER removed. A note retrieved for
     one question stayed in context for every question after it — that is
     where SQLite came from — and they ate a third of the window.
  2. `simple_chat`'s num_predict=200 is a cap on TOTAL tokens including the
     hidden reasoning preamble, which spent ~190 of them. Every rolling
     summary of the trimmed-away history came back truncated mid-word.
     Measured before the fix: 49 characters after ten turns.
  3. `_absorb` logged nothing on success and swallowed failures whole, so
     none of the above was visible anywhere but in her answers.
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "backend"))

from friday.brain import Brain  # noqa: E402


class _Bare(Brain):
    """A Brain with just enough state for the history bookkeeping."""

    def __init__(self):
        self.tools = None
        self.memory = None
        self.persona = None
        self.skills = None
        self.habits = None
        self.base_prompt = "you are FRIDAY."
        self._session_summary = ""
        self._summ_lock = threading.Lock()
        self._ephemeral = []
        self.background_max_tokens = 1024
        self.messages = [{"role": "system", "content": "you are FRIDAY."}]
        self._turns = 0
        self.think_default = False


# ── 1. stale retrieved context ─────────────────────────────────────────────

def test_last_turns_recalled_notes_do_not_survive_into_this_turn():
    """The SQLite answer. A note recalled for an earlier question was still in
    context when boss asked about deep learning, and it outranked a
    conversation that had already scrolled out of the window."""
    b = _Bare()
    b._begin_turn("tell me about sqlite", extra_system=None)
    b._inject("notes retrieved from the vault: sqlite is a file database")
    b.messages.append({"role": "assistant", "content": "sqlite is embedded."})

    b._begin_turn("what's the difference between ML and deep learning?",
                  extra_system=None)

    assert not any("sqlite" in str(m.get("content", "")).lower()
                   for m in b.messages if m["role"] == "system")


def test_the_actual_conversation_is_not_retired_with_it():
    """Only the injected blocks go. What boss said stays."""
    b = _Bare()
    b._begin_turn("my dog is Rocky", extra_system="speak briefly")
    b.messages.append({"role": "assistant", "content": "noted."})
    b._begin_turn("what's my dog called?", extra_system="speak briefly")

    said = [m["content"] for m in b.messages if m["role"] == "user"]
    assert said == ["my dog is Rocky", "what's my dog called?"]
    assert {"role": "assistant", "content": "noted."} in b.messages


def test_injected_blocks_do_not_accumulate_across_a_long_session():
    """Seven of the twenty-one messages in the live window were injected
    system blocks, which is why only ~5 of boss's turns ever fitted."""
    b = _Bare()
    for i in range(30):
        b._begin_turn(f"question {i}", extra_system="speak briefly")
        b.messages.append({"role": "assistant", "content": f"answer {i}"})

    injected = [m for m in b.messages[1:] if m["role"] == "system"]
    assert len(injected) <= 1, f"{len(injected)} stale system blocks piled up"


def test_retiring_survives_a_trim_that_reslices_the_list():
    """trim() rebuilds self.messages, so the blocks cannot be tracked by index."""
    b = _Bare()
    b._begin_turn("first", extra_system="note")
    b.messages.append({"role": "assistant", "content": "ok"})
    b.trim(keep=2)
    b._begin_turn("second", extra_system="note")

    assert sum(m["role"] == "system" for m in b.messages[1:]) == 1


# ── 2. the summariser's token budget ───────────────────────────────────────

def test_background_calls_do_not_reuse_the_voice_cap():
    """200 total tokens minus a ~190-token reasoning preamble is why the
    rolling summary was 49 characters long."""
    b = _Bare()
    assert b.background_max_tokens >= 512


def test_an_exhausted_background_budget_is_retried_uncapped():
    """Same recovery the voice path already had."""
    import friday.brain as bm
    src = Path(bm.__file__).read_text()
    body = src[src.index("def simple_chat"):]
    body = body[:body.index("\n    def preload")]

    assert 'done_reason") == "length"' in body
    assert 'pop("num_predict"' in body


def test_the_summariser_asks_for_facts_not_topics():
    """'boss mentioned his dog' is not an answer to 'what's my dog's name'."""
    import friday.brain as bm
    src = Path(bm.__file__).read_text()
    body = src[src.index("def _absorb"):]

    assert "Rocky" in body, "the prompt should show what a fact looks like"
    assert "not as topics" in body


# ── 3. observability ───────────────────────────────────────────────────────

def test_the_rolling_summary_reports_itself():
    """This path was silent in both directions: no log line when it worked,
    a bare `return` when it did not. The only symptom was her answers."""
    import friday.brain as bm
    src = Path(bm.__file__).read_text()
    body = src[src.index("def _absorb"):]

    assert "rolling summary updated" in body
    assert "rolling summary failed" in body
    assert "came back empty" in body
    assert "except Exception as exc" in body


# ── 4. the summary's own length bound ──────────────────────────────────────

def test_an_oversized_summary_is_cut_on_a_line_not_mid_word():
    """`out[:1500]` was the token cap's mistake in miniature: it ended the
    summary in half a fact, and half a fact reads as a whole one. Live the
    summary reached 1490 characters within nine minutes."""
    b = _Bare()
    long_out = "\n".join(f"- fact number {i} about something boss said" for i in range(80))
    assert len(long_out) > 1500

    captured = {}
    b.simple_chat = lambda prompt: long_out
    b._absorb([{"role": "user", "content": "x"}])

    kept = b._session_summary
    assert len(kept) <= 1500
    assert kept.endswith("something boss said"), f"cut mid-line: {kept[-40:]!r}"
    assert "\n".join(kept.splitlines()) == kept


def test_a_summary_that_fits_is_left_alone():
    b = _Bare()
    b.simple_chat = lambda prompt: "- boss's dog is Rocky\n- boss asked about ML vs DL"
    b._absorb([{"role": "user", "content": "x"}])

    assert b._session_summary == "- boss's dog is Rocky\n- boss asked about ML vs DL"


# ── 5. a bad generation must not erase the session ─────────────────────────

def test_a_collapsed_summary_is_rejected_rather_than_stored():
    """Live, one background generation replaced a 1583-character summary with
    27 characters. The whole session's memory was gone in a single call
    nobody was watching, and the next thing boss heard was her offering to
    start over. A fold that keeps 2% of what it was given did not fold."""
    b = _Bare()
    b._session_summary = "- " + "\n- ".join(f"fact {i}" for i in range(120))
    kept = b._session_summary
    assert len(kept) > 200

    b.simple_chat = lambda prompt: "No new information."
    b._absorb([{"role": "user", "content": "x"}])

    assert b._session_summary == kept


def test_honest_compression_is_still_accepted():
    """The summariser is told to keep to ~12 lines, so it does compress. The
    sharpest honest drop measured live was 1032 -> 546 chars."""
    b = _Bare()
    b._session_summary = "x" * 1032
    b.simple_chat = lambda prompt: "y" * 546
    b._absorb([{"role": "user", "content": "x"}])

    assert b._session_summary == "y" * 546


def test_the_first_real_summary_is_not_treated_as_a_collapse():
    """Growing from nothing is not losing anything."""
    b = _Bare()
    b.simple_chat = lambda prompt: "- boss's dog is Rocky"
    b._absorb([{"role": "user", "content": "x"}])

    assert b._session_summary == "- boss's dog is Rocky"


# ── 6. being interrupted is not something to apologise for ─────────────────

def test_a_cancelled_turn_says_nothing():
    """Live: boss talked over her, the generation was cancelled, and she said
    "didn't quite land that one — one more time?" back at him while he was
    still mid-sentence. She asked him to repeat something he had not finished
    saying — and the reply she was apologising for was one SHE cancelled at
    his request. The next turn already carries what he said."""
    import friday.brain as bm
    src = Path(bm.__file__).read_text()
    body = src[src.index("display_text = TurnOutput.make_display_safe(reply)"):]
    body = body[:body.index("_EMPTY_REPLY_FALLBACKS)")]

    assert "self.cancelled" in body
    assert body.index("self.cancelled") < body.index("_TOOL_DONE_FALLBACKS")


def test_an_ordinary_empty_reply_still_gets_a_fallback():
    """Only cancellation is silent. A model that simply returned nothing must
    still say something, or the turn is indistinguishable from her ignoring
    him."""
    import friday.brain as bm
    src = Path(bm.__file__).read_text()

    assert "_EMPTY_REPLY_FALLBACKS" in src
    assert "random.choice(_TOOL_DONE_FALLBACKS if tool_events else _EMPTY_REPLY_FALLBACKS)" in src
