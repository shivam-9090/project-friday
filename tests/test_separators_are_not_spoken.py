"""A markdown separator has no sound. Fed to the voice as a phrase it counted as
a failed one, so the whole reply was spoken a second time."""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "backend"))

from friday.tts import _finished_speaking, _speakable  # noqa: E402
from friday_core.turn import TurnOutput  # noqa: E402


@pytest.mark.parametrize("text", ["---", " * * * ", "…", "", None, "\n"])
def test_nothing_to_say(text):
    assert not _speakable(text)


@pytest.mark.parametrize("text", ["ok", "42", "नमस्ते", "- milk"])
def test_something_to_say(text):
    assert _speakable(text)


def test_separator_lines_are_removed_but_words_stay():
    out = TurnOutput.make_speech_safe("it's ten.\n\n---\n\nwell-known fact -- really")
    assert "---" not in out
    assert "it's ten." in out and "well-known fact -- really" in out


def _speaker(play):
    s = SimpleNamespace(_synthesized_chunks=0, _played_chunks=0)
    s._synth_t = threading.Thread(target=lambda: None, daemon=True)
    s._play_t = threading.Thread(target=play, args=(s,), daemon=True)
    s._synth_t.start()
    s._play_t.start()
    return s


def test_a_long_answer_is_not_mistaken_for_a_hang():
    def talk(s):
        for _ in range(6):
            time.sleep(0.1)
            s._played_chunks += 1

    assert _finished_speaking(_speaker(talk), patience=0.4)


def test_a_real_hang_is_still_reported():
    assert not _finished_speaking(_speaker(lambda s: time.sleep(5)), patience=0.3)


@pytest.mark.parametrize("text", ["on friday.</thinking>", "<thinking>hm</thinking>on friday.",
                                  "<think>hm</think>on friday."])
def test_thinking_tags_are_never_spoken(text):
    assert TurnOutput.make_speech_safe(text).strip() == "on friday."
