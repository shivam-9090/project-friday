"""The voice response contract — what a spoken reply is allowed to be.

P1.3.4 of plan.exucation.md, implementing `first.talk.md` §18.

    Voice and chat are fundamentally different.

    Respond with the minimum natural spoken answer that moves the
    conversation forward. Prefer one or two short sentences first. Expand only
    when needed. Do not read code, URLs, JSON, logs, or long lists aloud —
    summarize them and display the detail separately. You may acknowledge
    before a long tool action. Do not announce internal reasoning.

Two halves, and the project already had one of them.

**The instruction** existed as a single line buried in the assistant
(`_VOICE_BREVITY`), asking for "ONE short sentence". It never mentioned code,
URLs, JSON or logs, never permitted an acknowledgement before a slow tool, and
never forbade narrating reasoning. It also asked for one sentence where §18
asks for one or two — a difference that matters, because a model squeezed into
one sentence drops the second clause that made the answer useful.

**The enforcement** is the half that was missing entirely. `make_speech_safe`
strips code fences, inline code, JSON and markdown — and lets a bare URL
straight through to the speech engine, which reads it out character by
character:

    "aitch tee tee pee ess colon slash slash github dot com slash..."

The same is true of absolute file paths, log lines and long identifiers. A
prompt cannot be relied on for this: the model complies most of the time, and
"most of the time" is the definition of a bug you cannot reproduce.

So this module owns both: the words FRIDAY is told, and the guarantee that
holds whether or not she listened. `display_text` always keeps the full
detail — nothing here removes information from the user, it moves it from the
ear to the screen.
"""
from __future__ import annotations

import re

#: The voice-turn system instruction, verbatim from `first.talk.md` §18. Kept
#: here rather than inline in the assistant because the LiveKit worker and the
#: phone path need the same contract, and three copies of an instruction is
#: three subtly different assistants.
VOICE_SYSTEM_PROMPT = (
    "you are speaking out loud in a realtime conversation.\n"
    "- give the minimum natural spoken answer that moves the conversation "
    "forward. one or two short sentences first; expand only if asked.\n"
    "- never read code, urls, json, logs or long lists aloud. say what they "
    "mean in one line — the detail is already on his screen.\n"
    "- no preamble, no 'sure!', no 'certainly', no restating the question.\n"
    "- you may say a short acknowledgement before a slow tool action.\n"
    "- never narrate your reasoning or say what you are about to do next "
    "unless he asked."
)

#: Stops before trailing sentence punctuation, so "see https://x.com/a, then
#: check" keeps its comma. A greedy \S+ swallowed it and left "see the link
#: then check", which reads as a missing word rather than a hidden link.
_URL = re.compile(r"\b(?:https?://|www\.)\S*[^\s.,;:!?)\]]", re.IGNORECASE)
#: Absolute paths with at least two segments, and Windows drive paths. A bare
#: "/tmp" is a word people say; "/home/you/project-friday/backend" is
#: forty syllables of punctuation.
_PATH = re.compile(r"(?:(?<=\s)|^)(?:[A-Za-z]:)?(?:/|\\)[\w.\-]+(?:(?:/|\\)[\w.\-]+)+/?")
#: Log lines: a leading timestamp, or a bracketed level. Reading these aloud is
#: the clearest possible case of detail that belongs on a screen.
_LOG_LINE = re.compile(
    r"^\s*(?:\[?\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}|"
    r"\[(?:DEBUG|INFO|WARN|WARNING|ERROR|CRITICAL|TRACE)\]).*$",
    re.MULTILINE | re.IGNORECASE)
#: Hashes, uuids and long opaque identifiers. Twenty characters with no vowel
#: is not a word, and a speech engine will spell it.
_OPAQUE = re.compile(r"\b(?=[A-Za-z0-9_\-]{16,})(?:[A-Za-z0-9_\-]*\d[A-Za-z0-9_\-]*)\b")
#: A whole list line, marker and content. The content goes too: §18 asks for
#: the list to be SUMMARIZED, and stripping only the bullets leaves the items
#: read out as a run-on sentence, which is the same failure with worse prosody.
_LIST_ITEM = re.compile(r"^[ \t]*(?:[-*+\u2022]|\d+[.)])[ \t]+\S.*$", re.MULTILINE)
_SPACE = re.compile(r"[ \t]{2,}")


def _plural(count: int, one: str, many: str) -> str:
    return one if count == 1 else many


def unspeakable_to_pointers(text: str) -> str:
    """Replace what must not be read aloud with what it is.

    Never deletes silently: a URL becomes "the link", not nothing, so the
    sentence still parses and the user knows something is on screen. Deleting
    it would produce "i pushed it to — have a look", which sounds like a fault.
    """
    if not text:
        return ""

    text = _LOG_LINE.sub("", text)
    text = _URL.sub("the link", text)
    text = _PATH.sub(" the path", text)
    text = _OPAQUE.sub("that id", text)

    items = _LIST_ITEM.findall(text)
    if len(items) >= 4:
        # A spoken list of nine things is not a list, it is a queue the
        # listener has already lost track of.
        count = len(items)
        text = _LIST_ITEM.sub("", text).strip()
        # Whatever introduced the list usually ends in a colon, which reads as
        # an unfinished sentence once the list is gone.
        text = re.sub(r"[:\-\u2014]\s*$", "", text).strip()
        pointer = f"{count} of them — they're on your screen."
        text = f"{text} {pointer}".strip() if text else pointer

    text = _SPACE.sub(" ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    # Collapse the double spacing and stranded punctuation a substitution can
    # leave behind ("see the link .").
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    return text.strip()


def looks_unspeakable(text: str) -> bool:
    """Whether `text` contains anything §18 says must not be read aloud."""
    if not text:
        return False
    return bool(_URL.search(text) or _PATH.search(text)
                or _LOG_LINE.search(text) or _OPAQUE.search(text)
                or len(_LIST_ITEM.findall(text)) >= 4)
