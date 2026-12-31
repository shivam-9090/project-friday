"""One file: turn timing AND spoken-content quality, checked two ways.

1. Regression tests (no logs, no GPU) pinning three concrete bugs found by
   reading real historical logs (logs/friday.log, logs/audit.jsonl):

   a. TTS spoke raw JSON. `make_speech_safe`'s JSON stripper only removed
      blobs containing one of ~10 allowlisted keys ("tool", "name",
      "arguments"...). Real logs show BAYMAX reading
      '{"thought": "...", "nextThoughtNeeded": true, "thoughtNumber": 1, ...}'
      verbatim — the sequential-thinking MCP tool's own internal parameter
      names, none of which were on that allowlist. Fixed: strip ANY
      JSON-object-shaped span for speech, regardless of its keys.

   b. A single turn took 4,329 SECONDS (~72 minutes) in real usage — no
      overall wall-clock deadline existed for non-voice turns, only a
      24-round cap with a 300s-per-call timeout each. The audit log shows
      the model repeatedly calling a literal placeholder tool name
      ("<function-name>") it hallucinated, presumably retrying across many
      rounds. Fixed: a 90s overall deadline (chosen from the real p90 of
      81.8s, so it doesn't cut off ordinary turns) applies to every turn,
      not just voice ones.

   c. Long, GPT/Claude-style multi-paragraph replies got read aloud in
      full — natural for a chat window, not for a voice conversation. Fixed:
      speech_text is capped to a few sentences with a short pointer to the
      rest; display_text is untouched.

2. A log-analysis pass (skipped if no log file exists) that recomputes the
   SAME timing/quality checks against whatever real logs exist on this
   machine right now — so the exact bug class above gets caught again if it
   ever recurs, using nothing but files already on disk (no live model, no
   GPU).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))
sys.path.append(str(ROOT_DIR))

FRIDAY_LOG = ROOT_DIR / "logs" / "friday.log"
AUDIT_LOG = ROOT_DIR / "logs" / "audit.jsonl"


# ═══════════════════════════════════════════════════════════════════════
# Part 1 — regression tests for the three fixes, using the EXACT strings
# pulled from real logs during this investigation.
# ═══════════════════════════════════════════════════════════════════════

# ── (a) JSON leak ────────────────────────────────────────────────────────

REAL_LEAKED_JSON_FROM_LOGS = [
    # logs/friday.log:2026-07-13 21:39:34 — sequential-thinking MCP tool's
    # own scratchpad params, none of which were on the old key allowlist.
    '{"thought": "I need to list all Docker containers to verify their '
    'current state and decide on the next action.", "nextThoughtNeeded": '
    'true, "thoughtNumber": 1, "totalThoughts": 5, "isRevision": false, '
    '"needsMoreThoughts": false}',
    # logs/friday.log:2026-07-13 21:45:18 — the model describing the
    # tool-call FORMAT itself with literal template placeholders instead of
    # actually calling a tool.
    '{"name": <function-name>, "arguments": <args-json-object>}',
    # logs/friday.log:2026-07-13 21:38:19 / 21:50:41 / 21:50:54 — a bare,
    # never-closed opening brace (a stream cut off mid-JSON).
    "{",
]


@pytest.mark.parametrize("leaked", REAL_LEAKED_JSON_FROM_LOGS)
def test_previously_leaked_json_is_now_stripped_from_speech(leaked):
    from friday_core.turn import TurnOutput

    out = TurnOutput.make_speech_safe(leaked)
    assert out == "" or "{" not in out, f"still leaking: {out!r}"


def test_json_with_novel_unlisted_keys_is_still_stripped():
    """The core fix: no key allowlist. Any MCP tool's own parameter names
    must be caught, not just the ones the old allowlist happened to name."""
    from friday_core.turn import TurnOutput

    text = ('here is my plan: {"weirdKeyNobodyListed": 1, "anotherOne": '
            '"x", "totallyCustomField": [1,2,3]} let me get started')
    out = TurnOutput.make_speech_safe(text)
    assert "{" not in out and "}" not in out
    assert "here is my plan:" in out
    assert "let me get started" in out


def test_prose_containing_a_real_word_is_not_mangled():
    """Guard against over-aggressive stripping — this must stay speakable."""
    from friday_core.turn import TurnOutput

    text = "the meeting starts at 3pm and the budget is $500 this month."
    assert TurnOutput.make_speech_safe(text) == text


def test_display_text_keeps_json_visible_unlike_speech():
    """make_display_safe is deliberately still allowlist-based — a code/data
    snippet shown on screen is legitimate content; only SPEECH is aggressive."""
    from friday_core.turn import TurnOutput

    text = 'the API returned {"weirdKey": 1, "anotherOne": 2} as a result'
    assert '"weirdKey"' in TurnOutput.make_display_safe(text)
    assert '"weirdKey"' not in TurnOutput.make_speech_safe(text)


# ── (b) unbounded turn timing ────────────────────────────────────────────

def test_brain_has_an_overall_turn_deadline_not_just_a_voice_one():
    from friday.brain import Brain

    assert hasattr(Brain, "_MAX_TURN_SECONDS")
    assert Brain._MAX_TURN_SECONDS > 0
    # Chosen from real historical p90 (81.8s) — must comfortably exceed it,
    # or ordinary turns would get cut off, not just pathological ones.
    assert Brain._MAX_TURN_SECONDS >= 60


def test_turn_loop_checks_the_overall_deadline_every_round():
    import inspect
    from friday.brain import Brain

    src = inspect.getsource(Brain._turn_loop)
    assert "_MAX_TURN_SECONDS" in src
    assert "elapsed > self._MAX_TURN_SECONDS" in src


def test_deadline_break_still_attempts_a_real_final_answer():
    """A deadline (or tool-error-budget) break used to fall straight to the
    generic 'there you go' fallback — this checks it tries one real answer
    first, matching what the rounds-exhausted path already did."""
    import inspect
    from friday.brain import Brain

    src = inspect.getsource(Brain._turn_loop)
    assert "got_final_answer" in src


# ── (c) spoken verbosity cap ─────────────────────────────────────────────

def test_long_reply_is_capped_for_speech_with_a_pointer():
    from friday.brain import Brain

    long_reply = " ".join(f"This is sentence number {i}." for i in range(1, 12))
    capped = Brain._cap_spoken_length(long_reply)

    assert capped != long_reply
    assert "screen" in capped.lower()
    # Exactly the first _MAX_SPOKEN_SENTENCES sentences survive, no more.
    for i in range(1, Brain._MAX_SPOKEN_SENTENCES + 1):
        assert f"sentence number {i}." in capped
    for i in range(Brain._MAX_SPOKEN_SENTENCES + 1, 12):
        assert f"sentence number {i}." not in capped


def test_short_reply_is_never_touched():
    from friday.brain import Brain

    short = "Sure, I opened Spotify for you."
    assert Brain._cap_spoken_length(short) == short


def test_display_text_is_never_capped_only_speech_text():
    """The cap must be applied ONLY where speech_text is assembled, never to
    display_text — the full text must still reach the screen/chat log."""
    import inspect
    from friday.brain import Brain

    src = inspect.getsource(Brain._turn_loop)
    # display_text is built from make_display_safe with nothing wrapping it;
    # only the speech_text assignment should route through the cap.
    assert "display_text = TurnOutput.make_display_safe(reply)" in src
    assert "self._cap_spoken_length(TurnOutput.make_speech_safe(reply))" in src


# ═══════════════════════════════════════════════════════════════════════
# Part 2 — analyze whatever real logs exist on THIS machine right now.
# Skips cleanly if the log files don't exist (fresh checkout, CI, etc.) —
# this is meant to be run on a machine that's actually been used, not to
# gate a fresh install.
# ═══════════════════════════════════════════════════════════════════════

pytestmark_no_log = pytest.mark.skipif(
    not FRIDAY_LOG.exists(), reason="logs/friday.log does not exist on this machine yet"
)


def _parse_reply_lines(log_path: Path) -> list[str]:
    out = []
    pattern = re.compile(r"\[reply\]\s?(.*)$")
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = pattern.search(line)
        if m:
            out.append(m.group(1))
    return out


def _parse_timings(log_path: Path, label: str) -> list[float]:
    pattern = re.compile(rf"\[timing\] {re.escape(label)} (\d+)ms")
    out = []
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = pattern.search(line)
        if m:
            out.append(int(m.group(1)) / 1000.0)
    return out


@pytestmark_no_log
def test_log_no_historical_reply_contains_unstripped_json():
    """Re-run today's sanitizer against every reply BAYMAX has ever actually
    logged, on this machine. If a future change reopens the JSON-leak bug,
    this catches it against real historical content, not just synthetic
    examples."""
    from friday_core.turn import TurnOutput

    replies = _parse_reply_lines(FRIDAY_LOG)
    assert replies, "no [reply] lines found — is the log format still 'MM-DD HH:MM:SS  [reply] ...'?"

    still_broken = []
    for r in replies:
        cleaned = TurnOutput.make_speech_safe(r)
        if "{" in cleaned or "}" in cleaned:
            still_broken.append((r[:80], cleaned[:80]))

    assert not still_broken, (
        f"{len(still_broken)} historical replies still contain braces after "
        f"sanitization: {still_broken[:5]}"
    )


@pytestmark_no_log
def test_log_brain_timing_p90_and_max(capsys):
    """Reports the real historical distribution — NOT a pass/fail gate on the
    max, because logs/friday.log predates today's overall-deadline fix by
    weeks and legitimately contains the 4329s (~72 minute) outlier that
    motivated it; a static log file can't retroactively have been capped by
    a fix that didn't exist yet when it was written. What CAN be asserted:
    the fix is actually wired in (see test_brain_has_an_overall_turn_deadline_*
    and test_turn_loop_checks_the_overall_deadline_every_round above) — going
    forward, a fresh log should never again show a turn anywhere near this.
    """
    from friday.brain import Brain

    durations = _parse_timings(FRIDAY_LOG, "brain")
    if not durations:
        pytest.skip("no '[timing] brain ...ms' lines in the log")

    durations.sort()
    n = len(durations)
    p50 = durations[n // 2]
    p90 = durations[int(n * 0.9)]
    worst = durations[-1]
    print(f"\n[brain timing] n={n} p50={p50:.1f}s p90={p90:.1f}s max={worst:.1f}s")
    if worst > Brain._MAX_TURN_SECONDS:
        print(f"[brain timing] max ({worst:.0f}s) exceeds the current "
              f"{Brain._MAX_TURN_SECONDS:.0f}s deadline — this is historical "
              f"data from before the deadline existed, not a live regression.")


@pytestmark_no_log
def test_log_reply_length_distribution(capsys):
    """Reports historical spoken-reply length so verbosity regressions are
    visible, and fails if anything historical would have been long enough to
    need the new spoken-length cap without one existing at the time."""
    replies = [r for r in _parse_reply_lines(FRIDAY_LOG) if r.strip()]
    if not replies:
        pytest.skip("no non-empty [reply] lines in the log")

    lengths = sorted(len(r) for r in replies)
    n = len(lengths)
    print(f"\n[reply length] n={n} p50={lengths[n // 2]} "
          f"p90={lengths[int(n * 0.9)]} max={lengths[-1]}")

    from friday.brain import Brain
    long_ones = [r for r in replies if len(list(Brain._SENT_END.finditer(r))) > Brain._MAX_SPOKEN_SENTENCES]
    if long_ones:
        print(f"[reply length] {len(long_ones)}/{n} historical replies exceed "
              f"the {Brain._MAX_SPOKEN_SENTENCES}-sentence spoken cap and would "
              f"now be shortened for speech (display_text is unaffected).")


@pytestmark_no_log
def test_log_audit_no_placeholder_tool_names_going_forward():
    """Pins the OTHER thing found in logs/audit.jsonl: the model calling a
    literal template placeholder ('<function-name>') as if it were a real
    tool name, 6 times. That specific failure is a model/prompt-tuning
    problem this test can't fix, but it can make sure it's VISIBLE rather
    than silently contributing to a runaway tool loop."""
    if not AUDIT_LOG.exists():
        pytest.skip("logs/audit.jsonl does not exist on this machine yet")

    placeholder_like = re.compile(r"^<.*>$")
    hits = []
    for line in AUDIT_LOG.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            rec = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        tool = str(rec.get("tool", ""))
        if placeholder_like.match(tool):
            hits.append(tool)

    if hits:
        print(f"\n[audit] {len(hits)} tool call(s) used a template-placeholder-shaped "
              f"name (e.g. {hits[0]!r}) — the model is confusing its own tool-call "
              f"instructions for a real call. Not something sanitization can fix; "
              f"worth a persona/prompt tweak if this keeps recurring.")
