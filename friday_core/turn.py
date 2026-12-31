"""Typed turn result — the single contract between brain and all consumers.

Every conversation turn (voice, text, LiveKit, API) produces a TurnOutput.
Consumers (TTS, frontend, event bus, phone) read only the fields they need.
This eliminates the class of bugs where raw JSON, tool arguments, thinking
blocks, or markdown artifacts leak into speech or the chat display.
"""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field

# A leading [emotion] tag the model adds to colour TTS delivery (see
# backend/friday/assistant.py's _EMOTION_TAG and _parse_emotion) — the
# desktop voice loop strips this from each SPOKEN sentence individually,
# but that never touched the aggregate display_text built in
# TurnOutput.make_display_safe, so a raw "[neutral] ..." tag could reach
# the chat bubble/log even though the spoken audio was already clean.
# NOT anchored to the start. The tag is supposed to lead the reply, but the
# model does not always put it there — live: "just a quick reply: [neutral]
# i'm friday - your on-call assistant", where a ^-anchored pattern matched
# nothing and the raw tag reached the chat bubble. The emotion words are a
# closed set, so removing them wherever they appear as a bracketed tag is
# safe for ordinary prose.
_EMOTION_TAG = re.compile(
    r"\s*[\[(]\s*(happy|excited|calm|serious|sad|curious|neutral|thinking)\s*[\])]\s*",
    re.IGNORECASE,
)

# Small models invent tags of their own: "[done] boss, got you", "[noting] boss,
# added...", "[i'm checking the clock] one sec". Words in square brackets that
# OPEN a reply are stage directions. A link "[docs](...)", a checkbox "[x]" and
# brackets further on are real content and stay.
_LEADING_TAG = re.compile(r"^\s*\[\s*[a-z][a-z'’, \-]{1,48}\](?!\()\s*", re.IGNORECASE)


@dataclass
class ToolEvent:
    """One tool invocation within a turn."""
    name: str
    args: dict
    result: str
    risk_level: str = "R0"                # R0/R1/R2/R3


@dataclass
class TurnOutput:
    """The typed result of a single conversation turn.

    Fields:
        display_text:   Clean text for the frontend chat bubble. No JSON,
                        no code fences, no thinking blocks — but markdown
                        formatting (bold, lists) is kept for readability.
        speech_text:    Sanitized text safe for TTS. No JSON, no code, no
                        markdown formatting — just speakable natural language.
        tool_events:    List of tool calls that happened during this turn.
        generation_id:  UUID tagging this turn so stale/interrupted audio
                        chunks can be rejected.
        interrupted:    True if the user barged in during speech.
        thinking:       Raw model thinking content (debug only, never shown).
        raw_content:    Full raw model output (logging only).
    """
    display_text: str = ""
    speech_text: str = ""
    #: Whether the microphone should stay open for a follow-up (`first.talk.md`
    #: §18). Default True because conversation is the normal case; the sleep
    #: and shutdown paths set it False. Deliberately NOT inferred from the
    #: text — guessing "did that sound like an ending?" from wording is how a
    #: conversation gets cut off mid-thought.
    continue_listening: bool = True
    tool_events: list[ToolEvent] = field(default_factory=list)
    generation_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    interrupted: bool = False
    thinking: str = ""
    raw_content: str = ""

    @staticmethod
    def _strip_json_blobs(text: str, check_keys: list[str]) -> str:
        """Scan text and remove JSON objects that contain any of the check_keys.
        This handles nested JSON correctly, unlike regular expressions."""
        idx = 0
        while True:
            start_idx = text.find("{", idx)
            if start_idx == -1:
                break

            # Find matching }
            brace_count = 0
            end_idx = -1
            for i in range(start_idx, len(text)):
                char = text[i]
                if char == "{":
                    brace_count += 1
                elif char == "}":
                    brace_count -= 1
                    if brace_count == 0:
                        end_idx = i
                        break

            if end_idx != -1:
                candidate = text[start_idx:end_idx+1]
                has_key = any(f'"{k}"' in candidate for k in check_keys)
                if has_key:
                    text = text[:start_idx] + text[end_idx+1:]
                    continue
                else:
                    idx = start_idx + 1
            else:
                idx = start_idx + 1
        return text

    # A JSON object never has a legitimate reason to be read out loud, no
    # matter which keys it happens to use — this used to only strip objects
    # containing one of a specific allowlist of tool-call-shaped keys
    # ("tool", "name", "arguments"...). In real usage that missed anything
    # else JSON-shaped: an MCP tool's own internal scratchpad params (e.g.
    # sequential-thinking's {"thought": ..., "nextThoughtNeeded": ...,
    # "thoughtNumber": ...}) sailed straight through and got spoken verbatim,
    # confirmed in logs/friday.log. This is the generic version used only for
    # SPEECH — make_display_safe stays allowlist-based, since a code/data
    # snippet shown on screen is legitimate content a user might want to see.

    @staticmethod
    def _looks_like_json_object(candidate: str) -> bool:
        """True if `candidate` (a {...}-bounded span) is plausibly JSON, not
        just prose that happens to contain a literal brace pair."""
        import json
        import re

        try:
            json.loads(candidate)
            return True
        except Exception:  # noqa: BLE001
            pass
        # Not strictly valid JSON (e.g. a truncated/streamed fragment, or
        # Python-repr-ish quoting) — a quoted-key-followed-by-colon pattern is
        # still a strong, low-false-positive signal that this is JSON-shaped,
        # not spoken English (which essentially never contains `"word":`).
        return bool(re.search(r'"[^"\n]{1,60}"\s*:', candidate))

    @staticmethod
    def _strip_any_json_blobs(text: str) -> str:
        """Remove every JSON-object-shaped span from `text`, regardless of
        which keys it uses. Also removes a `{` that never finds a matching
        `}` before the end of the string — a bare, unclosed brace is always
        an artifact (a stream cut off mid-JSON), never legitimate spoken
        prose, so everything from that point to the end is dropped rather
        than left dangling.
        """
        idx = 0
        while True:
            start_idx = text.find("{", idx)
            if start_idx == -1:
                break

            brace_count = 0
            end_idx = -1
            for i in range(start_idx, len(text)):
                char = text[i]
                if char == "{":
                    brace_count += 1
                elif char == "}":
                    brace_count -= 1
                    if brace_count == 0:
                        end_idx = i
                        break

            if end_idx == -1:
                # Never closed — drop from here to the end of the string.
                text = text[:start_idx]
                break

            candidate = text[start_idx:end_idx + 1]
            if TurnOutput._looks_like_json_object(candidate):
                text = text[:start_idx] + text[end_idx + 1:]
                # re-scan from start_idx — don't advance idx, in case removing
                # this blob exposes another one immediately after it.
                continue
            idx = start_idx + 1
        return text

    @staticmethod
    def make_speech_safe(text: str) -> str:
        """Strip markdown/code/JSON/thinking from text for TTS.

        This is the single sanitizer for anything headed to TTS — the final
        full-reply pass at the end of every turn AND Brain._strip_for_tts()
        (used per-sentence while streaming) both call this. Consumers outside
        the brain module (LiveKit agent, API) can also call it directly
        without importing the full brain.
        """
        import re
        # <think>...</think>
        text = re.sub(r"<think(ing)?>.*?</think(ing)?>", "", text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"</?think(ing)?>", "", text, flags=re.IGNORECASE)   # a lone tag
        # <tool_call>...</tool_call>
        text = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"</?tool_call[^>]*>", "", text, flags=re.IGNORECASE)
        # ```code fences```
        text = re.sub(r"```[a-zA-Z]*\n?[\s\S]*?```", "", text, flags=re.DOTALL)
        # `inline code`
        text = re.sub(r"`[^`]+`", "", text)
        
        # ANY JSON-object-shaped blob, regardless of its keys — see
        # _strip_any_json_blobs for why this must not be limited to a
        # specific key allowlist (real MCP tools use their own key names,
        # e.g. sequential-thinking's "thought"/"thoughtNumber"/..., and those
        # used to sail straight through and get spoken verbatim).
        text = TurnOutput._strip_any_json_blobs(text)

        # Markdown formatting (keep words, strip syntax)
        text = re.sub(r"^\s*([-*_=])(?:\s*\1){2,}\s*$", "", text, flags=re.MULTILINE)  # --- rules
        text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
        text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
        text = re.sub(r"[*_]{1,3}([^*_]+)[*_]{1,3}", r"\1", text)
        text = re.sub(r"^\s*[-*+]\s+", "", text, flags=re.MULTILINE)
        text = re.sub(r"^\s*\d+\.\s+", "", text, flags=re.MULTILINE)
        # Cleanup
        text = re.sub(r"\[\s*\]", "", text)

        # A leading bracketed word is a delivery tag, never speech. Measured
        # over ten real generations: two replies reached speech_text as
        # "[neutral] what backend are you running?" and "[question] which repo
        # do you want to clone?" — and TTS would have said the word out loud.
        #
        # make_display_safe stripped these and make_speech_safe did not, and
        # the desktop loop only removed them per-sentence on the STREAMING
        # path, so the aggregate speech_text kept them on every other route.
        #
        # Not matched against the closed emotion vocabulary either: "[question]"
        # is not in it. Nobody says a bracketed word aloud, whatever it is, so
        # for SPEECH the safe rule is the general one.
        text = re.sub(r"^\s*[\[(]\s*[a-zA-Z][a-zA-Z\- ]{0,18}\s*[\])]\s*", "", text)
        text = _LEADING_TAG.sub("", text)

        # Emoji and other pictographs. kokoro has no pronunciation for them,
        # so they either come out as silence or as a mangled noise mid-word.
        # Live: she opened a quiz with "1️⃣ Q: in avengers doomsday..." and the
        # keycap went straight to the engine — the sanitizer handled the
        # markdown around it and left the symbol. Variation selectors and
        # keycap combiners go too, or "1️⃣" leaves a stray "1" glued to the
        # next word.
        text = re.sub(r"[\U0001F000-\U0001FAFF\U00002600-\U000027BF"
                      r"\U0001F1E6-\U0001F1FF\U00002190-\U000021FF"
                      r"\U00002B00-\U00002BFF\U0000FE00-\U0000FE0F"
                      r"\U000020D0-\U000020FF\U0001F900-\U0001F9FF]", "", text)

        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"  +", " ", text)

        # §18: never read urls, paths, logs, hashes or long lists aloud
        # (P1.3.4). Everything above this line strips things the model should
        # not have produced; this strips things it legitimately produced that
        # a SPEECH engine must not receive. A bare url used to sail through
        # here and be spelled out character by character — "aitch tee tee pee
        # ess colon slash slash" — and no prompt fixes that reliably, because
        # the model complies most of the time and "most of the time" is a bug
        # you cannot reproduce. display_text keeps the full detail.
        from friday_core.voice_contract import unspeakable_to_pointers

        return unspeakable_to_pointers(text)

    @staticmethod
    def make_display_safe(text: str) -> str:
        """Strip non-display artifacts (thinking, tool XML, raw JSON blobs,
        a leading [emotion] tag) but keep markdown formatting for the chat UI."""
        import re
        text = re.sub(r"<think(ing)?>.*?</think(ing)?>", "", text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"</?think(ing)?>", "", text, flags=re.IGNORECASE)   # a lone tag
        text = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"</?tool_call[^>]*>", "", text, flags=re.IGNORECASE)
        text = _EMOTION_TAG.sub("", text)
        text = _LEADING_TAG.sub("", text)

        # Remove JSON tool-call blobs but keep code fences (display can show code)
        text = TurnOutput._strip_json_blobs(text, ["tool", "name", "role", "content", "type", "action", "command", "result"])

        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()
