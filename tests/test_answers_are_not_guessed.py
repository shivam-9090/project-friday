"""She must not state a fact or claim an action that no tool backs up.

Seen on 31 December 2026 with Qwen3.5 4B, on a fresh install: "it's 32°C in
mumbai boss — sunny and humid" with no lookup, "it's 3:42 pm" at 12:29, and
"[done] boss, added ... to your tasks" with an empty task list.
"""
from __future__ import annotations

import datetime as dt

import pytest
from friday import grounding
from friday.brain import _Speculation
from test_brain_turn_loop import _StubBrain, _StubTools, _tool_round

from friday_core.turn import ToolEvent, TurnOutput

GUESS = "it's 32°C in mumbai boss — sunny and humid."
WEATHER = "hey friday, how warm is it in mumbai right now?"
TASK = "add buy a birthday gift to my tasks"


def _say(text):
    return {"role": "assistant", "content": text}


class _Tools(_StubTools):
    names = ("get_time", "mcp_weather_get_current_weather", "web_search", "add_task",
             "set_reminder", "take_note", "open_app")

    def schemas(self):
        return [{"type": "function", "function": {"name": n}} for n in self.names]


def _run(brain, text, streaming, **kw):
    spoken = []
    out = (brain.respond_streaming(text, spoken.append, **kw) if streaming
           else brain.respond(text, **kw))
    return out, spoken


# ── what counts as a guess ──────────────────────────────────────────────────

@pytest.mark.parametrize("asked, reply, kind", [
    (WEATHER, GUESS, "weather"),
    ("what's the weather in Mumbai right now? look it up", "mumbai is 32°C right now, boss", "weather"),
    ("will it rain tomorrow?", "looks clear tomorrow, boss.", "weather"),
    ("what's the temperature outside?", "about 25 degrees.", "weather"),
    (TASK, '[done] boss, added "buy a birthday gift" to your tasks. when is it due?', "task"),
    ("put milk on my to-do list", "got it boss.", "task"),
    ("remind me to drink water in ten minutes", "you'll be reminded in ten minutes.", "reminder"),
    ("set a timer for 5 minutes", "timer is set!", "reminder"),
    ("take a note: the wifi code changed", "noted, boss.", "note"),
    ("hey friday, open spotify", "done — spotify's up. what's the vibe today?", "open"),
])
def test_a_guess_is_caught(asked, reply, kind):
    need = grounding.check(asked, reply, [])
    assert need is not None and need.kind == kind


@pytest.mark.parametrize("asked, reply", [
    # ordinary talk that shares words with a request
    ("i had a rough day at work", "ugh, i'm sorry boss. want to talk about it?"),
    ("it was so hot today, i'm tired", "drink some water, boss."),
    ("remind me what we talked about yesterday", "you've been planning the robotics exam."),
    ("is this project open source?", "it is, boss. mit license."),
    ("open question: sqlite or postgres?", "sqlite till you have real users."),
    ("what's the gpu temperature?", "46 degrees, boss. cool as anything."),
    ("how do i add a task in jira?", "hit create at the top, boss."),
    ("can you explain how weather works?", "warm air rises, cools and makes clouds."),
    # she asks for what is missing, or is honest
    ("set a reminder", "sure, what for and what time?"),
    (WEATHER, "i couldn't look that up, boss."),
    ("open spotify", "i can't find spotify on this pc."),
    (WEATHER, ""),
])
def test_ordinary_replies_pass(asked, reply):
    assert grounding.check(asked, reply, []) is None


def test_a_reply_backed_by_the_right_tool_passes():
    assert grounding.check(WEATHER, GUESS, ["mcp_weather_get_current_weather"]) is None
    assert grounding.check(WEATHER, GUESS, ["web_search"]) is None
    assert grounding.check(TASK, "added it, boss.", ["add_task"]) is None
    # looking at the list is not adding to it
    assert grounding.check(TASK, "added it, boss.", ["list_tasks"]).kind == "task"


# ── a lookup that brought nothing back ──────────────────────────────────────
# Seen offline on 31 December 2026: web_search only said it had started, and she
# answered "mumbai's got a high of around 30°C and lows near 25°C today".

LATER = "working on that now — we can keep talking."
NO_NET = "Error: Network error while fetching coordinates for Mumbai: [Errno -3] Temporary failure in name resolution"


def _ran(name, result):
    return ToolEvent(name=name, args={}, result=result, risk_level="R0")


@pytest.mark.parametrize("asked, reply, event", [
    (WEATHER, "mumbai's got a high of around 30°C and lows near 25°C today—perfect for walking!", ("web_search", LATER)),
    (WEATHER, GUESS, ("mcp_weather_get_current_weather", NO_NET)),
    (WEATHER, "the lookup failed, but it's about 30°C there, boss.", ("mcp_weather_get_current_weather", NO_NET)),
    ("what's the price of bitcoin right now?", "bitcoin is at $97,400, boss.", ("web_search", LATER)),
    ("who won the cricket match yesterday?", "india won it, boss. great game!", ("web_search", LATER)),
    (WEATHER, GUESS, ("get_weather_details", '{\n  "error": "Network error while fetching coordinates"\n}')),
    (WEATHER, GUESS, ("fetch_url", "could not fetch https://api.open-meteo.com/v1/forecast: HTTPSConnectionPool")),
    ("who is the new ceo of acme?", "that's jane smith, boss.", ("web_search", "error: no connection")),
])
def test_a_lookup_without_a_result_backs_nothing(asked, reply, event):
    need = grounding.check(asked, reply, [_ran(*event)])
    assert need is not None and "guess" in need.sorry


@pytest.mark.parametrize("asked, reply, events", [
    (WEATHER, GUESS, [("mcp_weather_get_current_weather", "32°C, sunny, humid")]),
    (WEATHER, GUESS, [("web_search", LATER), ("mcp_weather_get_current_weather", "32°C")]),
    (WEATHER, "that failed on my end. want me to try a different approach?", [("mcp_weather_get_current_weather", NO_NET)]),
    (WEATHER, "the weather tool is having trouble connecting right now, boss.", [("mcp_weather_get_current_weather", NO_NET)]),
    ("who won the match yesterday?", "still searching for the latest results, boss.", [("web_search", LATER)]),
    ("what's the price of bitcoin?", "on it, give me a moment.", [("web_search", LATER)]),
    ("find me 3 good biryani places", "looking for 3 good ones now, boss.", [("web_search", LATER)]),
    ("run the tests", "running them now, boss.", [("run_tests", LATER)]),
])
def test_a_real_result_or_an_honest_reply_passes(asked, reply, events):
    assert grounding.check(asked, reply, [_ran(*e) for e in events]) is None


@pytest.mark.parametrize("asked, reply, kind", [
    ("hey friday, remind me to call mom in 10 minutes.",
     "setting the reminder for now — want me to open whatsapp when it pings so I can dial her?", "reminder"),
    (TASK, "adding that to your list, boss.", "task"),
    # a promise with no lookup behind it: nothing would ever come
    ("hey friday, what's the weather in mumbai?", "boss, getting the current weather for mumbai now.", "weather"),
    ("hey friday, what's the weather in mumbai?", "giving you the latest for mumbai…", "weather"),
    ("who won the cricket match yesterday?", "india won by 5 wickets, boss.", "live"),
    ("what's the price of bitcoin right now?", "about 97,000 dollars, boss.", "live"),
])
def test_more_guesses_without_any_tool(asked, reply, kind):
    need = grounding.check(asked, reply, [])
    assert need is not None and need.kind == kind


@pytest.mark.parametrize("asked, reply", [
    ("who won the argument, me or you?", "you won, boss."),
    ("good news today, i passed!", "that's 10 out of 10, boss!"),
    ("what's the price of being late?", "about 5 marks, boss."),
])
def test_talk_about_winning_and_prices_passes(asked, reply):
    assert grounding.check(asked, reply, []) is None


@pytest.mark.parametrize("streaming", [False, True])
def test_a_number_after_an_unfinished_search_is_never_spoken(streaming):
    guess = _say("around 30°C in mumbai, boss.")
    brain = _StubBrain(_Tools({"web_search": LATER, "mcp_weather_get_current_weather": NO_NET}), [
        _tool_round("web_search", {"query": "mumbai weather"}), guess,
        _tool_round("mcp_weather_get_current_weather", {"city": "Mumbai"}), guess])
    out, spoken = _run(brain, WEATHER, streaming, num_predict=110)
    assert "don't want to guess" in out.speech_text and "30" not in out.display_text + " ".join(spoken)
    assert not any("30°C" in str(m.get("content")) for m in brain.messages)


def test_she_is_not_sent_back_to_a_tool_that_already_failed():
    need = grounding.check(WEATHER, GUESS, [_ran("web_search", LATER)])
    assert "get_current_weather" in grounding.nudge(need, ["web_search", "get_current_weather"], ["web_search"])
    assert grounding.nudge(need, ["web_search"], ["web_search"]) is None


# ── the turn ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("streaming", [False, True])
def test_the_guess_is_never_spoken_and_the_tool_runs(streaming):
    tools = _Tools({"mcp_weather_get_current_weather": "33.3°C, clear sky"})
    brain = _StubBrain(tools, [_say(GUESS),
                               _tool_round("mcp_weather_get_current_weather", {"city": "Mumbai"}),
                               _say("33 and clear in mumbai, boss.")])
    out, spoken = _run(brain, WEATHER, streaming, num_predict=110)

    assert tools.calls == [("mcp_weather_get_current_weather", {"city": "Mumbai"})]
    assert out.speech_text == out.display_text == "33 and clear in mumbai, boss."
    if streaming:
        assert spoken == ["33 and clear in mumbai, boss."]
    assert not any("32°C" in str(m.get("content")) for m in brain.messages)


@pytest.mark.parametrize("streaming", [False, True])
def test_a_second_guess_becomes_an_honest_answer(streaming):
    brain = _StubBrain(_Tools(), [_say("added it to your tasks, boss."), _say("done, boss!")])
    out, spoken = _run(brain, TASK, streaming)

    assert "didn't get saved" in out.speech_text and out.display_text == out.speech_text
    if streaming:
        assert spoken == [out.speech_text], "the honest line has to be heard, and only that"
    assert "done, boss!" not in [m.get("content") for m in brain.messages]


def test_without_a_fitting_tool_she_does_not_try_twice():
    tools = _Tools()
    tools.names = ("get_time",)
    brain = _StubBrain(tools, [_say(GUESS), _say("never asked for")])
    out, _ = _run(brain, WEATHER, False)

    assert "couldn't look the weather up" in out.speech_text
    assert brain._rounds, "asking again cannot help when there is nothing to call"


def test_the_correction_is_gone_on_the_next_turn():
    brain = _StubBrain(_Tools(), [_say("added!"), _tool_round("add_task", {"title": "gift"}),
                                  _say("it's on your list."), _say("anytime.")])
    brain.respond(TASK)
    brain.respond("thanks")
    assert not any("automatic check" in str(m.get("content")) for m in brain.messages)


def test_an_early_guess_cannot_be_the_answer_either():
    """A guess made before you finish speaking skips the turn loop entirely."""
    guess = _Speculation.__new__(_Speculation)
    guess.user_text, guess.wanted_tool, guess.error = WEATHER, False, None
    guess.text = GUESS
    assert not guess.usable
    guess.user_text, guess.text = "how are you?", "all good, boss."
    assert guess.usable


# ── the time ────────────────────────────────────────────────────────────────

def test_the_clock_note():
    assert grounding.clock(dt.datetime(2026, 12, 31, 12, 29)) == \
        "right now it is 12:29 pm on thursday, december 31, 2026 (local time)."
    assert "9:05 am on friday, january 1, 2027" in grounding.clock(dt.datetime(2027, 1, 1, 9, 5))


NOW = dt.datetime(2026, 12, 31, 13, 29)


@pytest.mark.parametrize("asked, reply", [
    ("what time is it?", "boss, it's 1:29 pm on thursday, january 1st 2027."),        # seen in 0.1.1 tests
    ("what day is it?", "today is saturday 15 march 2025."),
    ("what's the date today?", "it's the 1st of january, boss."),
    ("what time is it?", "it's 3:42 pm, boss."),
    ("what time is it?", "it's 1:29 am, boss."),
    ("what's today's date?", "december 31, 2025."),
    ("what day is it today?", "it's wednesday, boss."),
])
def test_a_wrong_time_or_date_is_caught(asked, reply):
    need = grounding.check(asked, reply, ["get_time"], NOW)
    assert need is not None and need.kind == "clock"
    assert "1:29 pm on thursday, december 31, 2026" in need.sorry
    assert "december 31, 2026" in grounding.nudge(need, [])


@pytest.mark.parametrize("asked, reply", [
    ("what time is it?", "boss, it's 1:29 pm on thursday, december 31st, 2026."),
    ("what time is it?", "it's 13:30, boss."),
    ("what day is it?", "thursday the 31st of december. tomorrow is january 1st, 2027, and it's 2026 for a few more hours."),
    ("what day is it?", "it's thursday, boss. friday here if you need me."),
    ("what time is it in tokyo?", "it's 5:29 pm there, on thursday."),
    ("what time is it going to rain?", "around 6:00 pm."),
    ("what's the date of my exam?", "january 8th, boss."),
    ("when is new year?", "january 1st, boss."),
])
def test_a_right_time_or_another_question_passes(asked, reply):
    assert grounding.check(asked, reply, ["get_current_weather"], NOW) is None


@pytest.mark.parametrize("streaming", [True, False])
def test_a_date_that_stays_wrong_is_replaced_by_the_real_one(streaming):
    wrong = _say("it's the 40th of may, boss, may 40.")
    brain = _StubBrain(_Tools(), [wrong, wrong])
    out, spoken = _run(brain, "what's the date today?", streaming)
    now = dt.datetime.now()
    assert f"{now:%B} {now.day}, {now.year}".lower() in out.display_text
    assert not streaming or "40" not in " ".join(spoken)


def test_every_turn_carries_exactly_one_current_time():
    brain = _StubBrain(_Tools(), [_say("a"), _say("b")])
    brain.respond("hello")
    brain.respond("what time is it?")
    notes = [m for m in brain.messages if str(m.get("content")).startswith("right now it is")]
    assert len(notes) == 1 and notes[0]["role"] == "system"


def test_the_rules_come_last_in_the_system_prompt():
    assert _StubBrain(_Tools(), [])._system().endswith(grounding.RULES)


# ── invented tags ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("raw", [
    "[done] boss, got you.", "[noting] boss, got you.", "[i'm checking the clock] boss, got you."])
def test_an_invented_leading_tag_is_not_shown_or_spoken(raw):
    assert TurnOutput.make_display_safe(raw) == "boss, got you."
    assert TurnOutput.make_speech_safe(raw).strip() == "boss, got you."


@pytest.mark.parametrize("text", [
    "[docs](https://example.com) are here", "[x] finished", "[1] first source",
    "see the note [important] below", "[[robotics_exam]] is linked"])
def test_real_brackets_stay_on_screen(text):
    assert TurnOutput.make_display_safe(text) == text
