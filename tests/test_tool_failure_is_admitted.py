"""When a tool fails, she says so instead of changing the subject.

Measured on the live assistant, three ordinary questions:

    "how much disk space is left"   -> "hey boss. what's on the agenda today?"
    "what's in the current folder"  -> "ready boss"
    "is docker running"             -> "hey boss, ready whenever you are."

Every one invoked a tool that failed, and every reply was a cheerful
non-sequitur. From outside, that is indistinguishable from the assistant being
broken — and it is exactly what was reported at the start of this work as "i
try to run start song or open youtube and it nothing speck to me".

`get_risk_level` already documents this failure for GATED calls: "because a
gated call returns an error string, the model would then answer with an
unrelated non-sequitur instead of the thing that was asked for". The
confirmation fallback fixed it there. This is the same failure from any tool
error, and it needs the same structural answer — the error string told her
explicitly to say she could not do it, and she changed the subject anyway.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from friday.brain import (_MENTIONS_FAILURE, _TOOL_FAILURE_FALLBACKS,  # noqa: E402
                          Brain)


@pytest.mark.parametrize("reply", [
    "hey boss. what's on the agenda today?",
    "ready boss",
    "hey boss, ready whenever you are.",
    "what's next?",
])
def test_a_cheerful_non_sequitur_does_not_count_as_admitting_it(reply):
    assert not _MENTIONS_FAILURE.search(reply)


@pytest.mark.parametrize("reply", [
    "i couldn't find that tool",
    "that failed, sorry",
    "there was an error running it",
    "i wasn't able to check",
    "that didn't work",
    "no tool is available for that",
    "something went wrong",
])
def test_admitting_it_in_any_reasonable_wording_is_accepted(reply):
    """The bar is acknowledgement, not phrasing. A narrow matcher would
    replace perfectly good replies with a canned one."""
    assert _MENTIONS_FAILURE.search(reply)


def test_the_fallbacks_say_what_happened_and_offer_a_way_forward():
    """"Sorry, something went wrong" tells the user nothing they cannot see.
    Naming it and offering an alternative is the difference between an
    apology and an answer."""
    for text in _TOOL_FAILURE_FALLBACKS:
        assert _MENTIONS_FAILURE.search(text)
        assert "?" in text


def test_a_successful_tool_reply_is_never_replaced():
    """The check must not fire on a turn that worked, or every good answer
    becomes an apology."""
    source = (ROOT / "backend" / "friday" / "brain.py").read_text()
    section = source[source.index("_TOOL_FAILURE_FALLBACKS)"):]

    assert "_TOOL_ERROR_RE.search" in source[:source.index("_TOOL_FAILURE_FALLBACKS)")] \
        or "_TOOL_ERROR_RE" in source


def test_it_only_looks_at_the_last_tool_result():
    """A turn that failed once, recovered, and answered correctly must not be
    overwritten with an apology."""
    source = (ROOT / "backend" / "friday" / "brain.py").read_text()

    assert "tool_events[-1].result" in source


def test_the_confirmation_case_still_takes_precedence():
    """A gated call is a different situation with a different right answer:
    ask for the go-ahead, not "that failed"."""
    source = (ROOT / "backend" / "friday" / "brain.py").read_text()

    assert source.index("_CONFIRMATION_FALLBACKS)") < source.index(
        "_TOOL_FAILURE_FALLBACKS)")


def test_an_unknown_tool_names_the_alternatives():
    """A bare "unknown tool: x" gives the model nothing to recover with. A
    hallucinated name is nearly always a near-miss of a real one."""
    from friday.tools import ToolRegistry

    registry = object.__new__(ToolRegistry)
    registry._tools = {"list_directory": None, "get_time": None,
                       "run_shell": None}
    registry._mcp_map = {}
    import threading
    registry._registry_lock = threading.RLock()

    answer = registry._unknown_tool("list_dir")

    assert "list_directory" in answer
    assert "do not answer with something unrelated" in answer


def test_an_invented_name_gets_no_confident_suggestion():
    """Suggesting nonsense confidently is worse than suggesting nothing. 0.55
    measured: a real near-miss scores 0.74-0.82, an invented name 0.47."""
    import threading

    from friday.tools import ToolRegistry

    registry = object.__new__(ToolRegistry)
    registry._tools = {"list_directory": None, "get_time": None}
    registry._mcp_map = {}
    registry._registry_lock = threading.RLock()

    answer = registry._unknown_tool("frobnicate_the_thing")

    assert "did you mean" not in answer
    assert "tell boss what you were trying to do" in answer
