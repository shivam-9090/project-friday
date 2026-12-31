"""Deterministic speech-delivery planning.

The language model owns *what* FRIDAY says.  This module owns how that text is
packaged for a speech engine: phrase boundaries, bounded chunk sizes, and pause
intent.  Keeping that policy outside individual providers prevents Kokoro,
Piper, Edge, and future voices from developing subtly different turn rhythm.

**The first phrase is not like the others** (P1.3.3, `first.talk.md` §8).

    "The backend is healthy, but Redis restarted about two minutes ago.
     I'm checking why."

    1: "The backend is healthy,"
    2: "but Redis restarted about two minutes ago."
    3: "I'm checking why."

Splitting at the first comma is worth roughly half a second of silence, because
nothing can be heard until a phrase has been both generated AND synthesized.
Splitting at the *second* comma is worth nothing at all — by then she is
already talking, and every extra fragment is another separate synthesis call,
which is what made her voice choppy and gappy in the first place.

So the minimum phrase lengths below are relaxed for the FIRST phrase of a
response and enforced normally afterwards. Eagerness is bought with latency;
once there is no latency left to buy, it is just choppiness.

The guard against over-splitting short replies is `min_tail_chars`: an early
boundary only fires when enough text remains after it to be worth the extra
synthesis call. "Hi, sure." must not become two phrases — there is nothing to
overlap it with.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


_SENTENCE_END = re.compile(r"[.!?…।]+(?:[\"'\)\]]+)?(?=\s|$)|\n+")
_CLAUSE_END = re.compile(r"[,;:\u2014-]+(?=\s|$)")
_CONJUNCTION = re.compile(
    r"\s+(?:and|but|or|so|because|although|while|unless|yet)\s+",
    re.IGNORECASE,
)
_SPACE = re.compile(r"\s+")
_ABBREVIATIONS = {
    "dr", "mr", "mrs", "ms", "prof", "sr", "jr", "st", "vs", "etc",
    "e.g", "i.e", "a.m", "p.m",
}


@dataclass(frozen=True)
class DeliveryPhrase:
    """One independently synthesizable phrase and its intended trailing pause."""

    text: str
    boundary: str
    pause_after_ms: int

    @property
    def tts_text(self) -> str:
        """Text sent to a provider, with a soft stop for forced boundaries."""
        if self.boundary in {"conjunction", "forced"} and self.text[-1:] not in ",;:.!?":
            return self.text + ","
        return self.text


@dataclass(frozen=True)
class DeliveryPlan:
    """Provider-neutral delivery instructions for a complete spoken response."""

    source_text: str
    phrases: tuple[DeliveryPhrase, ...]
    emotion: str = "neutral"

    @property
    def synthesis_text(self) -> str:
        return " ".join(phrase.tts_text for phrase in self.phrases)


class DeliveryPlanner:
    """Build natural, bounded phrases without an additional model call."""

    def __init__(
        self,
        *,
        min_sentence_chars: int = 16,
        min_clause_chars: int = 30,
        min_conjunction_chars: int = 45,
        max_phrase_chars: int = 150,
        first_phrase_min_chars: int = 12,
        min_tail_chars: int = 25,
    ):
        self.min_sentence_chars = max(1, int(min_sentence_chars))
        self.min_clause_chars = max(self.min_sentence_chars, int(min_clause_chars))
        self.min_conjunction_chars = max(self.min_clause_chars, int(min_conjunction_chars))
        self.max_phrase_chars = max(self.min_conjunction_chars + 1, int(max_phrase_chars))
        # The first phrase buys time-to-first-audio; later phrases buy nothing
        # and cost a synthesis call each.
        self.first_phrase_min_chars = max(1, int(first_phrase_min_chars))
        # ...but only when there is enough left over to overlap with. "Hi,
        # sure." split in two is pure choppiness.
        self.min_tail_chars = max(0, int(min_tail_chars))

    @classmethod
    def from_config(cls, tts_cfg) -> "DeliveryPlanner":
        def number(name: str, default: int) -> int:
            value = getattr(tts_cfg, name, default)
            if not isinstance(value, (int, float, str)):
                return default
            try:
                return int(value)
            except (TypeError, ValueError):
                return default

        return cls(
            min_sentence_chars=number("min_sentence_chars", 16),
            min_clause_chars=number("min_clause_chars", 30),
            min_conjunction_chars=number("min_conjunction_chars", 45),
            max_phrase_chars=number("max_phrase_chars", 150),
            first_phrase_min_chars=number("first_phrase_min_chars", 12),
            min_tail_chars=number("min_tail_chars", 25),
        )

    @staticmethod
    def _period_is_internal(text: str, punctuation_start: int) -> bool:
        """Reject decimal, initial, and common-abbreviation periods."""
        if text[punctuation_start] != ".":
            return False
        previous = text[punctuation_start - 1] if punctuation_start else ""
        following = text[punctuation_start + 1] if punctuation_start + 1 < len(text) else ""
        if previous.isdigit() and following.isdigit():
            return True
        prefix = text[:punctuation_start]
        token_match = re.search(r"([A-Za-z](?:[A-Za-z.]*)?)$", prefix)
        token = token_match.group(1).lower() if token_match else ""
        dotted_initials = bool(re.fullmatch(r"(?:[a-z]\.)+[a-z]", token))
        return (
            token in _ABBREVIATIONS
            or dotted_initials
            or (len(token) == 1 and token.isalpha())
        )

    def find_boundary(self, text: str, *, final: bool = False,
                      eager: bool = False) -> tuple[int, str]:
        """Return ``(index, kind)`` for the next safe phrase boundary.

        `eager` relaxes the minimum phrase lengths for the FIRST phrase of a
        response, where a shorter phrase buys real silence back.

        It is strictly an ADDITION: the normal boundary is computed either way,
        and the relaxed one is used only when it is genuinely earlier and
        leaves `min_tail_chars` behind it. An early boundary with nothing after
        it is a second synthesis call for no gain — and an eager pass must
        never be able to LOSE a boundary the strict rules would have found,
        which is exactly what an early `break` did.
        """
        if not text:
            return -1, ""

        strict = self._scan(text, self.min_sentence_chars, self.min_clause_chars,
                            self.min_conjunction_chars)
        if eager:
            index, kind = self._earliest(text, self.first_phrase_min_chars)
            if (index > 0
                    and (strict[0] < 0 or index < strict[0])
                    and len(text) - index >= self.min_tail_chars):
                return index, kind

        if strict[0] >= 0:
            return strict

        if len(text) > self.max_phrase_chars:
            spaces = list(_SPACE.finditer(text[: self.max_phrase_chars + 1]))
            usable = [match for match in spaces if match.start() >= self.min_clause_chars]
            if usable:
                return usable[-1].start(), "forced"
            return self.max_phrase_chars, "forced"

        if final and text.strip():
            return len(text), "final"
        return -1, ""

    def _earliest(self, text: str, floor: int) -> tuple[int, str]:
        """The earliest usable boundary of ANY kind, at or after `floor`.

        Different from `_scan`, which prefers sentence boundaries because they
        are prosodically the best place to breathe. For the FIRST phrase the
        criterion is different: earliest wins, because the value being bought
        is silence removed from the front of the reply, and a clause boundary
        that arrives 40 characters sooner is worth more than a sentence
        boundary that reads slightly better.
        """
        candidates: list[tuple[int, str]] = []

        for match in _SENTENCE_END.finditer(text[: self.max_phrase_chars + 1]):
            if match.end() >= floor and not self._period_is_internal(text, match.start()):
                candidates.append((match.end(), "sentence"))
                break

        for match in _CLAUSE_END.finditer(text[: self.max_phrase_chars + 1]):
            if match.end() >= floor:
                candidates.append((match.end(), "clause"))
                break

        for match in _CONJUNCTION.finditer(text[: self.max_phrase_chars + 1]):
            if match.start() >= floor:
                candidates.append((match.start(), "conjunction"))
                break

        return min(candidates) if candidates else (-1, "")

    def _scan(self, text: str, min_sentence: int, min_clause: int,
              min_conjunction: int) -> tuple[int, str]:
        """The boundary search itself, at the given minimum phrase lengths."""
        for match in _SENTENCE_END.finditer(text):
            if match.end() < min_sentence:
                continue
            if self._period_is_internal(text, match.start()):
                continue
            if match.end() <= self.max_phrase_chars:
                return match.end(), "sentence"
            break

        for match in _CLAUSE_END.finditer(text[: self.max_phrase_chars + 1]):
            if match.end() >= min_clause:
                return match.end(), "clause"

        for match in _CONJUNCTION.finditer(text[: self.max_phrase_chars + 1]):
            if match.start() >= min_conjunction:
                return match.start(), "conjunction"

        return -1, ""

    @staticmethod
    def _pause_for(kind: str, text: str) -> int:
        if kind == "sentence":
            return 220 if text.rstrip().endswith(("?", "!")) else 170
        if kind == "clause":
            return 90
        if kind == "final":
            return 140
        return 65

    def _phrase(self, text: str, kind: str) -> DeliveryPhrase | None:
        clean = re.sub(r"\s+", " ", text).strip()
        if not clean:
            return None
        return DeliveryPhrase(clean, kind, self._pause_for(kind, clean))

    def plan(self, text: str, *, emotion: str | None = None) -> DeliveryPlan:
        stream = self.stream()
        phrases = stream.feed(text)
        phrases.extend(stream.close())
        clean_source = re.sub(r"\s+", " ", text or "").strip()
        return DeliveryPlan(clean_source, tuple(phrases), emotion or "neutral")

    def stream(self) -> "DeliveryStream":
        return DeliveryStream(self)


class DeliveryStream:
    """Incremental planner used while model tokens are still arriving."""

    def __init__(self, planner: DeliveryPlanner):
        self.planner = planner
        self._buffer = ""
        self._closed = False
        #: Whether anything has been spoken yet. Only the first phrase is
        #: allowed to be short — after it, eagerness costs a synthesis call and
        #: saves nothing.
        self._emitted = 0

    def feed(self, fragment: str) -> list[DeliveryPhrase]:
        """Add model output to the stream.

        **Fragments must be word-aligned.** A missing space between them is
        restored, because the caller (`Brain._stream_once` via `on_sentence`)
        hands over stripped, boundary-aligned chunks that would otherwise
        concatenate as "healthy,but". That repair is wrong for a sub-word
        token feed — "health" + "y," would become "health y," and reach TTS as
        two words — so anything wired to raw model tokens must buffer them to
        word boundaries before calling this.
        """
        if self._closed:
            raise RuntimeError("delivery stream is already closed")
        fragment = fragment or ""
        if self._buffer and fragment and not self._buffer[-1].isspace() and not fragment[0].isspace():
            self._buffer += " "
        self._buffer += fragment
        return self._drain(final=False)

    def close(self) -> list[DeliveryPhrase]:
        if self._closed:
            return []
        self._closed = True
        return self._drain(final=True)

    def _drain(self, *, final: bool) -> list[DeliveryPhrase]:
        phrases: list[DeliveryPhrase] = []
        while self._buffer:
            index, kind = self.planner.find_boundary(
                self._buffer, final=final, eager=(self._emitted == 0))
            if index < 0:
                break
            phrase = self.planner._phrase(self._buffer[:index], kind)
            self._buffer = self._buffer[index:].lstrip()
            if phrase is not None:
                phrases.append(phrase)
                self._emitted += 1
            if final and not self._buffer:
                break
        return phrases
