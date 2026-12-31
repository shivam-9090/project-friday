"""She must never go silently unanswered.

Regression introduced by the (correct) removal of the bogus
"<engine> stream produced no playable audio" error: the batch-retry in
`_stream_speak` was gated on `delivery_error is not None`, i.e. on whether
something THREW — not on whether any audio was actually delivered.

The turn's speech text, including `_turn_loop`'s own empty-reply fallback,
only reaches TTS through `on_sentence`. So a model round that streams no
content leaves real text to say and an untouched speaker. Previously that
was caught only by accident, via the bogus exception. With the false error
gone she said NOTHING at all — the live report was "i talk to it, never
responds".

The retry must therefore key on DELIVERY, not on exceptions.
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))
sys.path.append(str(ROOT_DIR))

from friday.assistant import Baymax  # noqa: E402
from friday.tts import TTSDelivery, TTSSynthesisError  # noqa: E402
from friday_core.turn import TurnOutput  # noqa: E402


class _Speaker:
    """A say_stream() speaker that records what it was fed and reports a
    delivery matching reality."""

    def __init__(self, raise_on_close=None):
        self.fed: list[str] = []
        self.emotion = None
        self._raise = raise_on_close

    def feed(self, text):
        self.fed.append(text)

    def interrupt(self):
        pass

    def close(self):
        if self._raise:
            raise self._raise
        return TTSDelivery("kokoro", len(self.fed), len(self.fed), False, ())


def _assistant(speaker, stream_content=""):
    """A Baymax with only the pieces _stream_speak touches."""
    b = object.__new__(Baymax)
    b._speak_lock = threading.RLock()
    b._awake_until = 0.0
    b.window = 60.0
    b._last_reply = ""
    b._spoke_at = 0.0
    b._think_cap = None
    b.cfg = MagicMock()
    b.emitted: list[tuple] = []
    b._emit = lambda kind, data="": b.emitted.append((kind, data))
    b._harvest_think = lambda: None
    b._make_monitor = lambda: None
    b._parse_emotion = lambda s: (None, s)
    b._report_tts_error = lambda exc, stage: b.emitted.append(("tts-error", f"{stage}:{exc}"))
    b._record_tts_delivery = staticmethod(lambda report, stage: None)
    b._speech_or_fallback = lambda display, speech: (speech or display or "").strip()

    b.tts = MagicMock()
    b.tts.say_stream.return_value = speaker
    # the batch retry path
    b.batch_spoken: list[str] = []

    def _say(text, emotion=None):
        b.batch_spoken.append(text)
        return TTSDelivery("kokoro", 1, 1, False, ())

    b.tts.say.side_effect = _say

    planner = MagicMock()
    planner.stream.return_value.feed.side_effect = lambda s: [MagicMock(tts_text=s)]
    planner.stream.return_value.close.return_value = []
    planner.plan.side_effect = lambda text, emotion=None: MagicMock(synthesis_text=text)
    b._delivery = lambda: planner
    return b


def _produce(content, speech_text):
    """A brain turn that streams `content` and returns `speech_text`."""
    def produce(on_sentence):
        if content:
            on_sentence(content)
        return TurnOutput(display_text=speech_text, speech_text=speech_text,
                          tool_events=[], thinking="", raw_content=speech_text)
    return produce


def test_a_turn_that_streamed_nothing_is_still_spoken_via_batch():
    """THE regression: empty streamed content + a real fallback speech_text
    must still come out of the speakers."""
    speaker = _Speaker()
    b = _assistant(speaker)

    reply = b._stream_speak(_produce("", "sorry, blanked for a second — go again?"))

    assert speaker.fed == [], "nothing was streamed, by construction"
    assert b.batch_spoken == ["sorry, blanked for a second — go again?"], (
        "she said NOTHING — the batch retry never fired"
    )
    assert reply.speech_text == "sorry, blanked for a second — go again?"


def test_a_turn_that_streamed_nothing_logs_no_bogus_tts_error():
    """The batch retry must fire WITHOUT re-introducing the false
    'Kokoro produced no playable audio' diagnosis that sent debugging at
    the TTS engine."""
    b = _assistant(_Speaker())

    b._stream_speak(_produce("", "one more time?"))

    assert not [e for e in b.emitted if e[0] == "tts-error"]


def test_a_normally_streamed_reply_is_not_spoken_twice():
    """The common path must not double-speak through the batch retry."""
    speaker = _Speaker()
    b = _assistant(speaker)

    b._stream_speak(_produce("it's 10:52.", "it's 10:52."))

    assert speaker.fed == ["it's 10:52."]
    assert b.batch_spoken == [], "the reply was spoken a second time"


def test_a_real_stream_failure_still_retries_and_reports():
    """The original purpose of the retry must survive."""
    speaker = _Speaker(raise_on_close=TTSSynthesisError("provider died"))
    b = _assistant(speaker)

    b._stream_speak(_produce("hello boss", "hello boss"))

    assert b.batch_spoken == ["hello boss"]
    assert [e for e in b.emitted if e[0] == "tts-error"], "a genuine failure must be reported"


def test_the_reply_still_reaches_the_screen_when_nothing_was_streamed():
    b = _assistant(_Speaker())

    b._stream_speak(_produce("", "go again?"))

    assert ("reply", "go again?") in b.emitted
