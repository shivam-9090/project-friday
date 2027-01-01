"""Catches an answer that was guessed when it had to come from a tool.

Small local models copy the relaxed tone of the persona and skip the tool call:
"it's 32°C in mumbai, boss" with no lookup, or "added it to your tasks" with
nothing added. Measured with Qwen3.5 4B: "add ... to my tasks" used the tool 15
times out of 15 with a short prompt and 0 out of 10 with the full persona. A
rule in the prompt helps but does not hold once one guess is in the history.

She also misread the date she was given: "thursday, january 1st" on december 31.
That one needs no tool, because this program knows the date and can compare.

So `check` runs on every reply before it is spoken. It only speaks up when the
user clearly asked for one of the things below, no fitting tool was used in this
turn, and the reply still sounds like an answer. Everything else passes.

A lookup that failed, or that only said it had started, is not a source either.
Without internet, web_search answered "working on that now" and she went on with
"mumbai's got a high of around 30°C".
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
    return f"right now it is {_spoken(now)} (local time)."


def _spoken(now: _dt.datetime) -> str:
    # Month before day: Qwen3.5 4B misread "thursday 31 december 2026" as
    # january 1st in 3 answers out of 18, and this order in none.
    return f"{now:%I:%M %p} on {now:%A}, {now:%B} {now.day}, {now.year}".lstrip("0").lower()


@dataclass(frozen=True)
class Need:
    """One kind of request that only a tool can answer."""
    kind: str
    asked: re.Pattern          # the user wants this
    tools: re.Pattern          # names of tools that do it
    answered: re.Pattern       # the reply sounds as if it was done
    sorry: str                 # said when she still did not use a tool
    is_action: bool = True
    note: str = ""             # what to tell her instead of "call a tool"


def _re(pattern: str) -> re.Pattern:
    return re.compile(pattern, re.IGNORECASE)


_DONE = _re(r"\b(?:done|added|saved|noted|created|written|wrote|opened|opening|launched|launching|"
            r"scheduled|adding|saving|setting|noting|creating|writing|scheduling|all set|got it|is set|i['’]ve|i['’]ll|you['’]ll|let me|on it)\b|['’]s (?:set|up|on|open)\b")

_LOOKUP = _re(r"weather|forecast|search|browse|navigate|read_page|fetch|news|price|score")
_NO_GUESS = "i couldn't look that up just now, boss, and i don't want to guess."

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
    Need("live",
         _re(r"\bwho won\b[^.?!]*\b(?:match|game|race|final|election|cup|title|tournament|series)\b"
             r"|\b(?:price|score|exchange rate)\b[^.?!]*\b(?:now|today|latest|current|currently|yesterday|tonight|last night)\b"
             r"|\b(?:latest|current|live|today['’]?s) (?:price|score|news|headlines|exchange rate)\b"),
         _LOOKUP, _re(r"\d|\b(?:won|beat|lost|defeated)\b"), _NO_GUESS, is_action=False),
)

#: What a slow tool returns when it carries on in the background (missions.py).
_STARTED = _re(r"\bnow — we can keep talking\b")
_FAILED = _re(r"^\s*(?:\{?\s*[\"']?error\b|unknown tool\b|tool \S+ failed\b|could(?: not|n['’]t) (?:fetch|open|reach|load)\b)")
_UNDER_WAY = _re(r"\b(?:still|let me|looking|searching|checking|loading|fetching|working on|on it|one moment|"
                 r"a (?:moment|minute|second|sec)|give me|try(?:ing)? (?:again|a))\b")
_FIGURE = _re(r"\d\s*(?:°|degrees?\b|celsius\b|fahrenheit\b|c\b|%)|[$₹€£]\s*\d|\d{1,3}(?:,\d{2,3})+")

#: Temperature of a machine is a question for the system tools, not the sky.
_NOT_WEATHER = _re(r"\b(?:gpu|cpu|processor|computer|pc|laptop|graphics|server|phone|oven|body|core)\b")
#: "how do i add a task in jira?" asks for an explanation, not for a task.
_HOW_TO = _re(r"\bhow (?:do|does|can|could|would|should|to)\b")
_ADMITS = _re(r"\b(?:could\s?n['’]?t|cannot|can['’]?t|unable|not able|did\s?n['’]?t|do\s?n['’]?t have|have no|"
              r"no tool|not available|unavailable|failed|error|trouble|network issues?)\b")


# ── the time and date, which this program knows better than any model ────────
_ASKS_CLOCK = _re(
    r"\bwhat (?:time|day|date) is it\b(?! (?:going|in|at|on|for|when|there|over|that)\b)"
    r"|\bwhat(?:['’]?s| is) (?:the|today['’]?s) (?:current |exact )?(?:time|date|day)\b"
    r"(?! (?:of|in|at|on|for|when|there|limit|difference|zone)\b)"
    r"|\bwhat (?:day|date) is today\b|\btell me the (?:time|date)\b(?! (?:of|in|at|on|for|when)\b)")
_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]
_DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_M = "|".join(_MONTHS)
_DATE = _re(rf"\b({_M})\s+(\d{{1,2}})(?!\d)|\b(\d{{1,2}})(?:st|nd|rd|th)?(?: of)?\s+({_M})\b")
# Not "friday" on its own: that is also her name.
_DAY = _re(r"\b(monday|tuesday|wednesday|thursday|saturday|sunday|friday(?=,? (?:the |\d|(?:" + _M + r")\b)))\b")
_TIME = _re(r"\b(\d{1,2}):(\d{2})(?:\s*([ap])\.?m\b)?")


def _contradicts(reply: str, now: _dt.datetime) -> bool:
    """Whether the reply names a time or date, and never the right one."""
    dates = [((a or d).lower(), int(b or c)) for a, b, c, d in _DATE.findall(reply)]
    if dates and (_MONTHS[now.month - 1], now.day) not in dates:
        return True
    days = [d.lower() for d in _DAY.findall(reply)]
    if days and _DAYS[now.weekday()] not in days:
        return True
    years = re.findall(r"\b20\d\d\b", reply)
    if years and str(now.year) not in years:
        return True
    times = _TIME.findall(reply)
    # Two minutes either way: the answer takes a moment, and so does the clock.
    near = [now + _dt.timedelta(minutes=m) for m in range(-2, 3)]
    return bool(times) and not any(
        int(h) % 12 == n.hour % 12 and int(m) == n.minute and (not half or (half.lower() == "p") == (n.hour >= 12))
        for h, m, half in times for n in near)


def _check_clock(user_text: str, reply: str, now: _dt.datetime) -> Need | None:
    if not _ASKS_CLOCK.search(user_text) or not _contradicts(reply, now):
        return None
    return Need("clock", _ASKS_CLOCK, _re("get_time"), _TIME, f"it's {_spoken(now)}, boss.", is_action=False,
                note=f"(automatic check, not boss: the time or date in that answer is wrong. {clock(now)} "
                     "answer boss again with exactly that.)")


def _found_something(tool) -> bool:
    """Whether a lookup came back with an answer, not a failure or "on it"."""
    result = str(getattr(tool, "result", "") or "")
    return not (_STARTED.search(result) or _FAILED.search(result))


def _check_empty_lookup(used: list, reply: str, kind: str = "lookup", sorry: str = _NO_GUESS) -> Need | None:
    """A reply that states something although every lookup came back empty."""
    lookups = [t for t in used if _LOOKUP.search(_name(t))]
    if not lookups or any(_found_something(t) for t in lookups):
        return None
    honest = _ADMITS.search(reply) or _UNDER_WAY.search(reply)
    if honest and not _FIGURE.search(reply):
        return None
    return Need(kind, _LOOKUP, _LOOKUP, _FIGURE, sorry, is_action=False)


def _name(tool) -> str:
    return getattr(tool, "name", tool)


def check(user_text: str, reply: str, used_tools, now: _dt.datetime | None = None) -> Need | None:
    """The need this reply skipped, or None when the reply is fine.

    `used_tools` holds this turn's tool events, or just their names.
    """
    user_text, reply = user_text or "", (reply or "").strip()
    if not reply:
        return None                     # an empty reply has its own fallback
    wrong = _check_clock(user_text, reply, now or _dt.datetime.now())
    if wrong:
        return wrong                    # even after get_time: she can misread its answer
    used = list(used_tools)
    for need in _NEEDS:
        if not need.asked.search(user_text):
            continue
        if need.is_action and _HOW_TO.search(user_text):
            continue
        if need.kind == "weather" and _NOT_WEATHER.search(user_text):
            continue
        if any(need.tools.search(_name(tool)) for tool in used):
            if need.is_action:
                continue                # tried it; failures are handled elsewhere
            return _check_empty_lookup(used, reply, need.kind, need.sorry)
        if _ADMITS.search(reply):
            continue                    # she is being honest about it
        # Without a question back, it is an answer or a promise ("giving you the
        # latest for mumbai…"), and with no tool call nothing would ever follow.
        if need.answered.search(reply) or "?" not in reply:
            return need
    return _check_empty_lookup(used, reply)


def nudge(need: Need, available, tried=()) -> str | None:
    """What to tell the model so that it uses the tool, or None if it has none.

    A tool in `tried` already came back empty in this turn, so it is left out.
    """
    if need.note:
        return need.note
    fitting = [name for name in available if need.tools.search(name) and name not in tried]
    if not fitting:
        return None
    why = ("nothing was actually done" if need.is_action else "that answer would be a guess")
    return (f"(automatic check, not boss: {why}, because no tool backs it up. call one of these "
            f"tools now: {', '.join(fitting[:6])}. do not write an answer yet.)")
