"""Pre-rendered openers cover the cascade's dead air.

Measured turn budget: silence wait 0.45s + STT 0.15s + LLM first word 0.43s
+ synthesizing that first phrase 0.38-0.61s = ~1.4-1.6s before any sound.
That last term is structural — in a cascade no audio can exist until a phrase
is both generated AND synthesized — so the gap is FILLED rather than shrunk:
short phrases synthesized once at startup, played instantly (a queue put, not
a synth) when a turn is still silent at opener_delay_ms.

The invariants that matter: a fast turn is never prefixed with filler, a
barged turn stays silent, and an opener must never be mistaken for the reply
itself (that would suppress the batch-retry that speaks the empty-reply
fallback).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "backend"))

from friday.openers import DEFAULT_PHRASES, OpenerCache, from_config  # noqa: E402


class _FakeTTS:
    speed = 1.0

    def __init__(self):
        self.synthesized = []

    def _synth_one(self, text, speed):
        self.synthesized.append(text)
        return ([0.0, 0.1, 0.0], 24000)


class _FakeSpeaker:
    def __init__(self, supports_pcm=True):
        self.pcm = []
        self.text = []
        if supports_pcm:
            self.feed_pcm = self._feed_pcm

    def _feed_pcm(self, samples, sr):
        self.pcm.append((samples, sr))

    def feed(self, s):
        self.text.append(s)


# ── warmup ──────────────────────────────────────────────────────────────────

def test_every_phrase_is_synthesized_once_up_front():
    tts = _FakeTTS()
    cache = OpenerCache(tts, ["one sec.", "on it."], delay_ms=700)

    cache.warm(background=False)

    assert tts.synthesized == ["one sec.", "on it."]
    assert cache.available


def test_nothing_is_available_before_warmup():
    cache = OpenerCache(_FakeTTS(), ["one sec."], delay_ms=700)
    assert cache.available is False
    assert cache.pick() is None


def test_a_synth_failure_never_propagates():
    """An opener is a nicety; it must never take a turn (or startup) down."""
    tts = _FakeTTS()
    tts._synth_one = MagicMock(side_effect=RuntimeError("engine down"))
    cache = OpenerCache(tts, ["one sec."], delay_ms=700)

    cache.warm(background=False)

    assert cache.available is False


def test_an_engine_without_a_compatible_synth_yields_no_openers():
    class _Odd:
        speed = 1.0

        def _synth_one(self, text, voice, rate, pitch):   # different signature
            raise AssertionError("should not be called successfully")

    cache = OpenerCache(_Odd(), ["one sec."], delay_ms=700)
    cache.warm(background=False)

    assert cache.available is False


# ── firing ──────────────────────────────────────────────────────────────────

def _armed(delay_ms=40, skip=lambda: False, supports_pcm=True):
    cache = OpenerCache(_FakeTTS(), ["one sec."], delay_ms=delay_ms)
    cache.warm(background=False)
    speaker = _FakeSpeaker(supports_pcm=supports_pcm)
    timer = cache.arm(speaker, should_skip=skip)
    return cache, speaker, timer


def test_a_slow_turn_gets_an_opener():
    _, speaker, _ = _armed()
    time.sleep(0.25)

    assert len(speaker.pcm) == 1, "the opener never played"
    assert speaker.text == [], "an opener must not be re-synthesized as text"


def test_a_fast_turn_is_never_prefixed_with_filler():
    """Cancelling the timer is what the real speech path does the instant it
    has something to say."""
    _, speaker, timer = _armed(delay_ms=200)
    timer.cancel()
    time.sleep(0.35)

    assert speaker.pcm == []


def test_a_turn_that_already_started_speaking_skips_the_opener():
    """The race the cancel can lose: the timer fires just as real speech
    begins, so should_skip is re-checked at fire time."""
    _, speaker, _ = _armed(delay_ms=40, skip=lambda: True)
    time.sleep(0.25)

    assert speaker.pcm == []


def test_a_barged_turn_stays_silent():
    barged = {"v": False}
    cache = OpenerCache(_FakeTTS(), ["one sec."], delay_ms=40)
    cache.warm(background=False)
    speaker = _FakeSpeaker()
    cache.arm(speaker, should_skip=lambda: barged["v"])
    barged["v"] = True
    time.sleep(0.25)

    assert speaker.pcm == []


def test_an_engine_that_cannot_take_pcm_is_skipped_silently():
    _, speaker, timer = _armed(supports_pcm=False)

    assert timer is None
    time.sleep(0.15)
    assert speaker.text == []


def test_arming_before_warmup_does_nothing():
    cache = OpenerCache(_FakeTTS(), ["one sec."], delay_ms=10)
    assert cache.arm(_FakeSpeaker(), should_skip=lambda: False) is None


# ── an opener is NOT the reply ──────────────────────────────────────────────

def test_feed_pcm_is_not_counted_as_synthesized_or_fed():
    """close() uses those counters to decide whether a real delivery happened.
    Counting an opener would make an empty turn look delivered and suppress
    the batch retry that speaks the fallback."""
    from friday.tts import _KokoroStream

    s = object.__new__(_KokoroStream)
    import queue
    s._audio = queue.Queue()
    s._interrupted = False
    s._fed_chunks = 0
    s._synthesized_chunks = 0
    s._opener_chunks = 0

    s.feed_pcm([0.0, 0.1], 24000)

    assert s._opener_chunks == 1
    assert s._fed_chunks == 0
    assert s._synthesized_chunks == 0
    assert s._audio.qsize() == 1


def test_feed_pcm_is_ignored_once_interrupted():
    from friday.tts import _KokoroStream

    s = object.__new__(_KokoroStream)
    import queue
    s._audio = queue.Queue()
    s._interrupted = True
    s._opener_chunks = 0

    s.feed_pcm([0.0], 24000)

    assert s._audio.qsize() == 0


# ── config ──────────────────────────────────────────────────────────────────

def test_zero_delay_disables_the_feature():
    cfg = MagicMock()
    cfg.tts.opener_delay_ms = 0
    assert from_config(cfg, _FakeTTS()) is None


def test_an_empty_phrase_list_disables_the_feature():
    cfg = MagicMock()
    cfg.tts.opener_delay_ms = 700
    cfg.tts.openers = []
    assert from_config(cfg, _FakeTTS()) is None


def test_the_shipped_config_enables_openers():
    from friday import config

    cfg = config.load(str(ROOT / "backend" / "config.yaml"))
    cache = from_config(cfg, _FakeTTS())

    assert cache is not None
    assert cache.delay == pytest.approx(0.7)
    assert cache.phrases, "openers are configured but empty"


def test_openers_are_short_enough_to_be_filler():
    """A long opener defeats the purpose — it delays the real answer."""
    from friday import config

    cfg = config.load(str(ROOT / "backend" / "config.yaml"))
    for phrase in from_config(cfg, _FakeTTS()).phrases:
        assert len(phrase.split()) <= 4, f"{phrase!r} is too long for filler"
