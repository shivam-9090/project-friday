"""P1.3.4 — what a spoken reply is allowed to be.

Acceptance criterion from plan.exucation.md:

    voice replies are 1-2 sentences by default; code/URLs/JSON never reach
    TTS; display retains full detail.

`first.talk.md` §18 states the contract as three fields — `speech_text`,
`display_text`, `continue_listening` — and a system instruction. The project
had the first two fields and a one-line version of the instruction. What was
missing was the ENFORCEMENT.

`make_speech_safe` stripped code fences, inline code, JSON and markdown, and
let a bare URL through to the speech engine, which reads it out character by
character: "aitch tee tee pee ess colon slash slash github dot com slash". The
same for absolute paths, log lines and hashes.

A prompt cannot be relied on for this. The model complies most of the time,
and "most of the time" is the definition of a bug you cannot reproduce.

Nothing here removes information from the user. It moves it from the ear to
the screen: display_text always keeps the full detail.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from friday_core.turn import TurnOutput  # noqa: E402
from friday_core.voice_contract import (  # noqa: E402
    VOICE_SYSTEM_PROMPT, looks_unspeakable, unspeakable_to_pointers)


# ── urls ────────────────────────────────────────────────────────────────────

def test_a_url_is_never_spoken():
    """The live shape of the bug: a link read out character by character."""
    spoken = TurnOutput.make_speech_safe("pushed it to https://github.com/foo/bar")

    assert "http" not in spoken
    assert "github.com" not in spoken


def test_a_url_becomes_something_rather_than_nothing():
    """Deleting it produces "i pushed it to — have a look", which sounds like
    a fault. The sentence still has to parse."""
    spoken = unspeakable_to_pointers("pushed it to https://github.com/foo/bar, have a look")

    assert spoken == "pushed it to the link, have a look"


def test_a_bare_www_link_counts_too():
    assert "www." not in unspeakable_to_pointers("try www.example.com/thing")


# ── paths ───────────────────────────────────────────────────────────────────

def test_a_long_absolute_path_is_not_spoken():
    spoken = unspeakable_to_pointers(
        "it's in /home/you/project-friday/backend/friday/audio.py now")

    assert spoken == "it's in the path now"


def test_a_windows_path_is_not_spoken():
    assert "Users" not in unspeakable_to_pointers(r"open C:\Users\jmp\notes\a.md please")


def test_an_ordinary_word_with_a_slash_is_left_alone():
    """Over-stripping eats real content. "and/or" is a word people say."""
    assert unspeakable_to_pointers("do it and/or tell me") == "do it and/or tell me"


# ── logs and identifiers ────────────────────────────────────────────────────

def test_a_log_line_is_dropped():
    spoken = unspeakable_to_pointers(
        "2026-08-11 10:22:01 ERROR redis timeout\nthe backend is fine.")

    assert spoken == "the backend is fine."


def test_a_bracketed_level_line_is_dropped():
    spoken = unspeakable_to_pointers("[ERROR] connection refused\nit recovered.")

    assert spoken == "it recovered."


def test_a_commit_hash_is_not_spelled_out():
    assert unspeakable_to_pointers("commit a9f3e21bb7cc4419 landed") == \
        "commit that id landed"


def test_an_ordinary_long_word_is_left_alone():
    """"internationalization" has no digits and is a word. Stripping it would
    be worse than the bug."""
    text = "the internationalization work is finished"

    assert unspeakable_to_pointers(text) == text


# ── lists ───────────────────────────────────────────────────────────────────

def test_a_long_list_becomes_a_pointer():
    """A spoken list of nine things is not a list, it is a queue the listener
    has already lost track of."""
    spoken = unspeakable_to_pointers(
        "here they are:\n- one\n- two\n- three\n- four\n- five")

    assert spoken == "here they are 5 of them — they're on your screen."


def test_a_short_list_is_still_spoken():
    """Three things is a sentence, not a list."""
    text = "three things:\n1. one\n2. two\n3. three"

    assert unspeakable_to_pointers(text) == text


def test_the_list_items_themselves_do_not_survive():
    """Stripping only the bullets leaves the items read out as a run-on
    sentence — the same failure with worse prosody."""
    spoken = unspeakable_to_pointers(
        "todo:\n- rebuild the index\n- restart redis\n- check the logs\n- deploy")

    assert "rebuild" not in spoken
    assert "4 of them" in spoken


# ── ordinary speech is untouched ────────────────────────────────────────────

@pytest.mark.parametrize("text", [
    "the backend is healthy, but redis restarted about two minutes ago.",
    "yes, boss.",
    "i'm checking why.",
    "spotify is playing now.",
    "it took 3.5 minutes, which is slower than usual.",
])
def test_a_normal_reply_passes_through_unchanged(text):
    assert unspeakable_to_pointers(text) == text
    assert looks_unspeakable(text) is False


def test_detection_agrees_with_rewriting():
    for text in ("see https://x.com/a", "in /a/b/c/d.py", "[WARN] slow",
                 "a:\n- 1\n- 2\n- 3\n- 4"):
        assert looks_unspeakable(text) is True


def test_empty_text_is_handled():
    assert unspeakable_to_pointers("") == ""
    assert looks_unspeakable("") is False


# ── display keeps everything ────────────────────────────────────────────────

def test_display_text_keeps_the_url_the_speech_dropped():
    """Nothing is removed from the user — it moves from the ear to the
    screen."""
    reply = "pushed it to https://github.com/foo/bar"

    assert "github.com" in TurnOutput.make_display_safe(reply)
    assert "github.com" not in TurnOutput.make_speech_safe(reply)


def test_display_text_keeps_the_code_block():
    reply = "run this:\n```bash\ndocker restart backend\n```"

    assert "docker restart" in TurnOutput.make_display_safe(reply)
    assert "docker restart" not in TurnOutput.make_speech_safe(reply)


def test_display_text_keeps_the_full_list():
    reply = "todo:\n- one\n- two\n- three\n- four\n- five"

    assert "three" in TurnOutput.make_display_safe(reply)


# ── continue_listening ──────────────────────────────────────────────────────

def test_the_contract_has_all_three_fields():
    turn = TurnOutput(display_text="d", speech_text="s")

    assert turn.speech_text == "s"
    assert turn.display_text == "d"
    assert turn.continue_listening is True


def test_conversation_is_the_default():
    assert TurnOutput().continue_listening is True


def test_it_is_emitted_rather_than_inferred_from_the_wording():
    """Guessing "did that sound like an ending?" from the text cuts a
    conversation off mid-thought in one direction and leaves the mic hot in
    the other."""
    source = (ROOT / "backend" / "friday" / "assistant.py").read_text()

    assert '_emit("continue_listening", False)' in source
    assert source.count('_emit("continue_listening", False)') == 2  # sleep, shutdown


def test_the_api_serialises_it():
    source = (ROOT / "apps" / "api" / "main.py").read_text()

    assert '"continue_listening"' in source


def test_the_api_tolerates_an_older_turn_output():
    source = (ROOT / "apps" / "api" / "main.py").read_text()

    assert 'getattr(turn_output, "continue_listening", True)' in source


# ── the instruction ─────────────────────────────────────────────────────────

def test_the_instruction_covers_everything_section_eighteen_asks_for():
    prompt = VOICE_SYSTEM_PROMPT.lower()

    assert "one or two short sentences" in prompt      # not "ONE sentence"
    for forbidden in ("code", "urls", "json", "logs", "long lists"):
        assert forbidden in prompt, f"§18's {forbidden} rule is missing"
    assert "acknowledgement" in prompt or "acknowledge" in prompt
    assert "reasoning" in prompt


def test_there_is_one_copy_of_the_instruction():
    """Three copies of this is three subtly different assistants."""
    source = (ROOT / "backend" / "friday" / "assistant.py").read_text()

    assert "_VOICE_BREVITY = VOICE_SYSTEM_PROMPT" in source


def test_the_voice_note_still_carries_it():
    source = (ROOT / "backend" / "friday" / "assistant.py").read_text()
    body = source[source.index("def _voice_note"):]
    body = body[:body.index("\n    def ", 10)]

    assert "_VOICE_BREVITY" in body


# ── found on real model output ──────────────────────────────────────────────

@pytest.mark.parametrize("reply,spoken", [
    ("[neutral] what backend are you running?", "what backend are you running?"),
    ("[question] which repo do you want to clone?", "which repo do you want to clone?"),
    ("(calm) the backend is healthy", "the backend is healthy"),
    ("[thinking]  checking that now", "checking that now"),
])
def test_a_leading_delivery_tag_never_reaches_tts(reply, spoken):
    """Measured over ten real generations: two replies reached speech_text
    with the tag intact, and TTS would have said the word out loud.

    make_display_safe stripped these and make_speech_safe did not, and the
    desktop loop only removed them per-sentence on the STREAMING path — so the
    aggregate speech_text kept them on every other route.
    """
    assert TurnOutput.make_speech_safe(reply) == spoken


def test_the_tag_is_not_matched_against_the_emotion_vocabulary():
    """"[question]" is not an emotion, and it still reached TTS. Nobody says a
    bracketed word aloud, whatever it is, so for SPEECH the general rule is the
    safe one."""
    assert TurnOutput.make_speech_safe("[urgency] check redis now") == "check redis now"


@pytest.mark.parametrize("text", [
    "[1] the first item is important",
    "he said [redacted] and left",
    "the array is [a, b, c]",
])
def test_ordinary_bracketed_text_survives(text):
    """Only a LEADING bracketed word is a tag. Over-stripping would eat real
    content, which is worse than the bug."""
    assert TurnOutput.make_speech_safe(text) == text


def test_the_voice_cap_leaves_room_for_the_reasoning_preamble():
    """Measured: at 110 the budget was spent inside gpt-oss's hidden reasoning
    on 5 of 8 real turns, each triggering the uncapped retry — which saves the
    answer and doubles the latency. At 300 and above, zero.

    The cap was never what made her brief: at 512 she still stopped at 167
    tokens on her own."""
    import yaml

    cfg = yaml.safe_load((ROOT / "backend" / "config.yaml").read_text())

    assert cfg["llm"]["voice_max_tokens"] >= 300
