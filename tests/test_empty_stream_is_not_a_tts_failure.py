"""An empty reply is not a TTS failure.

All three streaming speakers raised `TTSSynthesisError: <engine> stream
produced no playable audio` when close() found nothing had played — even
when nothing had ever been FED to them.

That misdiagnosis had a real cost. When a reasoning model burned its entire
token budget before emitting any content (see
test_reasoning_budget_truncation.py), every single turn logged:

    [tts-error] voice delivery failed during stream:
    TTSSynthesisError: Kokoro stream produced no playable audio

pointing squarely at Kokoro, which was working perfectly and simply had
nothing to speak. A stream fed zero sentences must report zero chunks, not
an engine failure — the caller already handles an empty reply itself.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))

from friday.tts import TTSSynthesisError, _EdgeStream, _KokoroStream, _PiperStream  # noqa: E402

STREAMS = [_KokoroStream, _EdgeStream, _PiperStream]
IDS = ["kokoro", "edge", "piper"]


def _stream_never_fed(cls):
    """A stream instance with its worker threads bypassed, fed nothing."""
    s = object.__new__(cls)
    s._fed_chunks = 0
    s._synthesized_chunks = 0
    s._played_chunks = 0
    s._interrupted = False
    s._synth_error = None
    s._play_error = None
    s._synth_failed = False
    s._playback_evidence = []

    class _NoopThread:
        def join(self, timeout=None):
            pass

        def is_alive(self):
            return False

    class _NoopQueue:
        def put(self, item):
            pass

    s._synth_t = _NoopThread()
    s._play_t = _NoopThread()
    s._in = _NoopQueue()
    return s


@pytest.mark.parametrize("cls", STREAMS, ids=IDS)
def test_a_stream_that_was_never_fed_does_not_raise(cls):
    report = _stream_never_fed(cls).close()

    assert report.synthesized_chunks == 0
    assert report.played_chunks == 0
    assert report.delivered is False


@pytest.mark.parametrize("cls", STREAMS, ids=IDS)
def test_a_stream_that_was_fed_but_played_nothing_still_raises(cls):
    """The genuine failure this check exists for must survive: sentences went
    in, no audio came out."""
    s = _stream_never_fed(cls)
    s._fed_chunks = 2
    s._synthesized_chunks = 2

    with pytest.raises(TTSSynthesisError):
        s.close()


@pytest.mark.parametrize("cls", STREAMS, ids=IDS)
def test_all_engines_agree_so_switching_engines_cannot_change_the_verdict(cls):
    """The two STT engines silently disagreeing is what let the weaker one
    hallucinate in production; don't repeat that here."""
    assert _stream_never_fed(cls).close().delivered is False
