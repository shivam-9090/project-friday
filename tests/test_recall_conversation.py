"""She can look at the conversation she is in.

Live, repeatedly (logs/live-memory.log, logs/live-buds.log): boss said "check
for the memory", "check your memory first of all", "we talk about check whole
memory". She had no tool that reads the conversation — `recall` searches the
Obsidian vault, which is notes someone wrote once — so she invented
`get_system_memory`, then a tool literally called `assistant`, and finally
told him "the tool i tried isn't available".

    [kernel/shadow] Compiler reject for 'get_system_memory': Unknown tool
    [tool] assistant({...}) -> error: there is no tool called 'assistant'
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "backend"))

from friday.tools import ToolRegistry  # noqa: E402


class _Brain:
    def __init__(self, messages, summary=""):
        self.messages = messages
        self._session_summary = summary


def _reg(brain):
    reg = object.__new__(ToolRegistry)
    reg.brain = brain
    return reg


def _convo():
    return [
        {"role": "system", "content": "you are FRIDAY."},
        {"role": "user", "content": "my dog is Rocky"},
        {"role": "assistant", "content": "noted, Rocky it is."},
        {"role": "user", "content": "what's the difference between ML and DL?"},
        {"role": "assistant", "content": "all DL is ML, not all ML is DL."},
    ]


def test_it_returns_what_boss_actually_said():
    out = _reg(_Brain(_convo()))._recall_conversation()
    assert "boss: my dog is Rocky" in out
    assert "you: noted, Rocky it is." in out


def test_the_system_prompt_is_not_part_of_the_conversation():
    out = _reg(_Brain(_convo()))._recall_conversation()
    assert "you are FRIDAY." not in out


def test_the_rolling_summary_comes_too():
    """It is the only record of the early session once trimming has run —
    the raw messages for those turns are gone."""
    out = _reg(_Brain(_convo(), summary="- boss set a water reminder"))._recall_conversation()
    assert "boss set a water reminder" in out
    assert "summarised" in out


def test_a_query_surfaces_the_matching_lines_first():
    out = _reg(_Brain(_convo()))._recall_conversation("dog")
    assert out.index("lines mentioning") < out.index("the exchange itself")
    assert "Rocky" in out


def test_a_query_that_matches_nothing_still_returns_the_conversation():
    """Answering "nothing found" to "what were we talking about" is the
    failure this tool exists to prevent."""
    out = _reg(_Brain(_convo()))._recall_conversation("quantum tunnelling")
    assert "boss: my dog is Rocky" in out


def test_empty_messages_are_skipped():
    """A cancelled turn leaves an empty assistant message behind."""
    msgs = _convo() + [{"role": "assistant", "content": ""}]
    out = _reg(_Brain(msgs))._recall_conversation()
    assert "you: \n" not in out


def test_it_says_so_rather_than_crashing_when_unwired():
    reg = object.__new__(ToolRegistry)
    reg.brain = None
    assert "cannot reach" in reg._recall_conversation()


def test_the_orchestrator_closes_the_link():
    """The registry is built before the brain, so nothing wires itself."""
    src = (ROOT / "friday_core" / "orchestrator.py").read_text()
    assert "self.tools.brain = self.brain" in src
    assert src.index("self.brain = Brain(") < src.index("self.tools.brain = self.brain")


def test_the_description_tells_her_when_to_reach_for_it():
    """She has ~150 tools. One named `recall` already exists and searches
    something else, so the description has to carry the distinction."""
    src = (ROOT / "backend" / "friday" / "tools.py").read_text()
    block = src[src.index('"recall_conversation"'):]
    block = block[:block.index("self._recall_conversation")]

    assert "check your memory" in block
    # the literals wrap, so match either side of the break
    assert "not " in block and "the notes in the vault" in block
    assert "for notes use `recall`" in block
