"""Pre-synthesized conversational openers — closing the dead-air gap.

Measured turn budget before this existed (see the latency notes in
config.yaml's `openers` block):

    silence wait 0.45s + STT 0.15s + LLM first word 0.43s
      + synthesizing that first phrase 0.38-0.61s   ->  ~1.4-1.6s of silence

The last term is the one nothing else can remove: in a cascade (STT -> LLM ->
TTS) no audio can exist until a phrase has been generated AND synthesized.
A native speech-to-speech model emits audio ~100-300ms in because it has no
separate synthesis step; a cascade structurally cannot.

So instead of shortening that gap, fill it. A handful of short phrases are
synthesized ONCE at startup and kept as raw PCM. If a turn hasn't produced
any speech yet by `delay_ms`, one plays immediately (queue put, no synthesis
— microseconds), and the real reply follows behind it in the same ordered
stream. It only fires on turns that are actually slow, so quick replies are
untouched and she never prefixes a snappy answer with filler.
"""
from __future__ import annotations

import random
import threading

DEFAULT_PHRASES = (
    "sure thing, boss.",
    "one sec.",
    "on it.",
    "let me see.",
    "right.",
)


class OpenerCache:
    """Short phrases pre-synthesized to PCM, ready to play instantly."""

    def __init__(self, tts, phrases=None, delay_ms: int = 700):
        self.tts = tts
        self.phrases = tuple(p for p in (phrases or DEFAULT_PHRASES) if str(p).strip())
        self.delay = max(0.0, delay_ms / 1000.0)
        self._clips: list[tuple] = []      # [(samples, sr)]
        self._lock = threading.Lock()
        self._ready = threading.Event()

    # ── warmup ──────────────────────────────────────────────────────────────
    def warm(self, background: bool = True) -> None:
        """Synthesize every phrase once. Runs off the startup path by default —
        it costs a few hundred ms per phrase and nothing needs it immediately."""
        if not self.phrases:
            self._ready.set()
            return
        if background:
            threading.Thread(target=self._warm, daemon=True).start()
        else:
            self._warm()

    def _warm(self) -> None:
        clips = []
        for phrase in self.phrases:
            try:
                res = self._synth(phrase)
            except Exception:  # noqa: BLE001 — an opener is never worth a crash
                res = None
            if res is not None:
                clips.append(res)
        with self._lock:
            self._clips = clips
        self._ready.set()

    def _synth(self, phrase: str):
        """Synthesize one phrase to (samples, sr), or None.

        Engines expose different private synth signatures (Kokoro takes a
        speed, Edge takes voice/rate/pitch), so only the shape this needs is
        assumed, and anything unsupported simply yields no opener.
        """
        synth = getattr(self.tts, "_synth_one", None)
        if synth is None:
            return None
        try:
            return synth(phrase, getattr(self.tts, "speed", 1.0))
        except TypeError:
            return None

    # ── use ─────────────────────────────────────────────────────────────────
    @property
    def available(self) -> bool:
        with self._lock:
            return bool(self._clips)

    def pick(self):
        """A random cached clip as (samples, sr), or None if none are ready."""
        with self._lock:
            return random.choice(self._clips) if self._clips else None

    def arm(self, speaker, should_skip) -> threading.Timer | None:
        """Play an opener through `speaker` if the turn is still silent at
        `delay`. Returns the timer so the caller can cancel it.

        `should_skip()` is re-checked at fire time: by then the real reply may
        have started, or the user may have barged in, and in either case the
        opener must not play.
        """
        if self.delay <= 0 or not self.available:
            return None
        feed_pcm = getattr(speaker, "feed_pcm", None)
        if feed_pcm is None:
            return None      # engine can't take pre-rendered audio; skip silently

        def fire():
            try:
                if should_skip():
                    return
                clip = self.pick()
                if clip is not None:
                    feed_pcm(clip[0], clip[1])
            except Exception:  # noqa: BLE001
                pass

        timer = threading.Timer(self.delay, fire)
        timer.daemon = True
        timer.start()
        return timer


def from_config(cfg, tts) -> OpenerCache | None:
    """Build the cache from config, or None when disabled."""
    tcfg = getattr(cfg, "tts", None)
    if tcfg is None:
        return None
    delay = int(getattr(tcfg, "opener_delay_ms", 700) or 0)
    if delay <= 0:
        return None                      # 0 disables the feature outright
    phrases = getattr(tcfg, "openers", None)
    if phrases is not None and not phrases:
        return None                      # explicit empty list also disables
    return OpenerCache(tts, phrases, delay)
