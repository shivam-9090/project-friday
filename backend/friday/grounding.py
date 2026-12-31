"""Catches an answer that was guessed when it had to come from a tool.

Small local models copy the relaxed tone of the persona and skip the tool call:
"it's 32°C in mumbai, boss" with no lookup, or "added it to your tasks" with
nothing added. Measured with Qwen3.5 4B: "add ... to my tasks" used the tool 15
times out of 15 with a short prompt and 0 out of 10 with the full persona. A
rule in the prompt helps but does not hold once one guess is in the history.

So `check` runs on every reply before it is spoken. It only speaks up when the
user clearly asked for one of the things below, no fitting tool was used in this
turn, and the reply still sounds like an answer. Everything else passes.
"""
from __future__ import annotations

import datetime as _dt
import re
from dataclasses import dataclass

#: Goes at the very end of the system prompt: after the persona, so it wins.
RULES = """## doing things and stating facts (this beats everything above)
- you can only DO something by calling a tool. the examples above leave the call out because they only show tone. if boss asks you to add, save, set, open or note something: call the tool first, then say it's done.
- never say you added, saved, set, opened or noted something unless a tool result in THIS turn says so.
- weather, prices, news and scores change. look them up with a tool every time, even if you said something about them earlier. never guess a number.
- if there is no tool for it, or it fails, say so plainly."""


def clock(now: _dt.datetime | None = None) -> str:
    """The note that tells her what time it is. Without it she made one up."""
    now = now or _dt.datetime.now()
    return now.strftime("right now it is %A %d %B %Y, %I:%M %p (local time).").lower()


@dataclass(frozen=True)
class Need:
    """One kind of request that only a tool can answer."""
    kind: str
    asked: re.Pattern          # the user wants this
    tools: re.Pattern          # names of tools that do it
    answered: re.Pattern       # the reply sounds as if it was done
    sorry: str                 # said when she still did not use a tool
    is_action: bool = True


def _re(pattern: str) -> re.Pattern:
    return re.compile(pattern, re.IGNORECASE)


_DONE = _re(r"\b(?:done|added|saved|noted|created|written|wrote|opened|opening|launched|launching|"
            r"scheduled|all set|got it|is set|i['’]ve|i['’]ll|you['’]ll|let me|on it)\b|['’]s (?:set|up|on|open)\b")

_NEEDS = (
    Need("weather",
         _re(r"\b(?:what['’]?s|what is|how['’]?s|how is|tell me|check|get|show|give me)\b[^.?!]*\b(?:weather|forecast)\b"
             r"|\b(?:what['’]?s|what is|tell me|check)\b[^.?!]*\btemperature\b(?=[^.?!]*\b(?:in|outside|today|tomorrow|now|tonight)\b)"
             r"|\bhow (?:hot|warm|cold|humid|windy) (?:is it|will it be)\b"
             r"|\b(?:is it|will it|is it going to) (?:rain|snow)(?:ing)?\b"
             r"|\bneed an umbrella\b|^\W*(?:weather|forecast)\b"),
         _re(r"weather|forecast|web_search|browse|navigate|read_page|fetch"),
         _re(r"\d\s*(?:°|degrees?\b|celsius\b|fahrenheit\b|c\b|%)|\b(?:sunny|cloud(?:y|s)|clear|rain(?:y|ing)?|humid|"
             r"warm|hot|cold|chilly|cool|dry|snow(?:ing|y)?|windy|let me|checking)\b"),
         "i couldn't look the weather up just now, boss, and i don't want to guess.",
         is_action=False),
    Need("task",
         _re(r"\b(?:add|put)\b[^.?!]*\b(?:to|on|in)\b[^.?!]*\b(?:tasks?|to-?do(?:s| list)?|task list)\b"
             r"|\b(?:add|create|make)\b (?:a |an |another )?(?:new )?(?:task|to-?do)\b"),
         _re(r"add_task|add_goal"), _DONE,
         "that one didn't get saved to your tasks, boss. say it once more?"),
    Need("reminder",
         _re(r"\bremind me\b(?! (?:what|who|why|how|where|when|which|of what)\b)"
             r"|\bset (?:a|an|another|my) (?:new )?(?:reminder|alarm|timer)\b"),
         _re(r"reminder|start_focus|alarm|timer"), _DONE,
         "that reminder didn't get set, boss. tell me again, with the time?"),
    Need("note",
         _re(r"\b(?:take|make|write|add) (?:a |another |down a )?(?:quick )?note\b|\bnote (?:that|this|down)\b"
             r"|\bwrite (?:this|that|it) down\b"),
         _re(r"note|remember|journal|save_document|write_file"), _DONE,
         "that note didn't get saved, boss. say it once more?"),
    Need("open",
         _re(r"^\W*(?:(?:hey |ok |okay )?friday\W+)?(?:please |can you |could you |would you )*(?:open|launch)\b(?! (?:source|question|minded)\b)"),
         _re(r"open|launch|youtube|navigate|play|run_shell"), _DONE,
         "i didn't manage to open that, boss. want me to try again?"),
)

#: Temperature of a machine is a question for the system tools, not the sky.
_NOT_WEATHER = _re(r"\b(?:gpu|cpu|processor|computer|pc|laptop|graphics|server|phone|oven|body|core)\b")
#: "how do i add a task in jira?" asks for an explanation, not for a task.
_HOW_TO = _re(r"\bhow (?:do|does|can|could|would|should|to)\b")
_ADMITS = _re(r"\b(?:could\s?n['’]?t|cannot|can['’]?t|unable|not able|did\s?n['’]?t|do\s?n['’]?t have|have no|"
              r"no tool|not available|unavailable|failed|error)\b")


def check(user_text: str, reply: str, used_tools) -> Need | None:
    """The need this reply skipped, or None when the reply is fine."""
    user_text, reply = user_text or "", (reply or "").strip()
    if not reply:
        return None                     # an empty reply has its own fallback
    used = list(used_tools)
    for need in _NEEDS:
        if not need.asked.search(user_text):
            continue
        if (_HOW_TO if need.is_action else _NOT_WEATHER).search(user_text):
            continue
        if any(need.tools.search(name) for name in used):
            continue                    # tried it; failures are handled elsewhere
        if _ADMITS.search(reply):
            continue                    # she is being honest about it
        if need.answered.search(reply) or (need.is_action and "?" not in reply):
            return need
    return None


def nudge(need: Need, available) -> str | None:
    """What to tell the model so that it uses the tool, or None if it has none."""
    fitting = [name for name in available if need.tools.search(name)]
    if not fitting:
        return None
    why = ("nothing was actually done" if need.is_action else "that answer would be a guess")
    return (f"(automatic check, not boss: {why}, because no tool was used. call one of these "
            f"tools now: {', '.join(fitting[:6])}. do not write an answer yet.)")
