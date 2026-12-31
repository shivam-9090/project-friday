"""A failed shell command was invisible to the Brain.

`run_shell` prefixes a NONZERO exit code (`[exit 1] ...`), but
`Brain._looks_like_tool_error` did not recognize that prefix. Consequences,
all silent:

  * `[exit 1] done (no output).` — the model was literally told "done" for a
    command that failed, so it reported success to the user.
  * `[exit 2] ls: cannot access '/nope'...` — a clear failure, still not
    counted as one.
  * Neither counted against the repeated-tool-error budget, so a command
    failing over and over never broke the tool loop.

The heuristic is deliberately anchored and conservative (a web result that
merely mentions "common errors" must NOT count — see test_brain_turn_loop),
so this adds one anchored, unambiguous pattern rather than loosening it.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))

from friday.brain import Brain  # noqa: E402


@pytest.mark.parametrize("result", [
    "[exit 1] done (no output).",
    "[exit 1] failed (no output).",
    "[exit 127] command not found",
    "[exit 2] ls: cannot access '/nope': No such file or directory",
    "[exit 4] ",
])
def test_a_nonzero_exit_is_recognized_as_a_failure(result):
    assert Brain._looks_like_tool_error(result)


@pytest.mark.parametrize("result", [
    # exit 0 is never prefixed by run_shell, but be explicit that success
    # and success-shaped output stay clean.
    "done (no output).",
    "hello world",
    "saved to friday-notes/2026-08-07_report.md",
    # The original false-positive this heuristic was tightened to avoid:
    # ordinary content that merely talks about exits/errors.
    'Top result: "understanding [exit 0] status codes in bash"',
    "the deploy script logs [exit 0] on success",
])
def test_ordinary_output_is_still_not_a_failure(result):
    assert not Brain._looks_like_tool_error(result)


def _shell_registry(tmp_path):
    """A registry that runs shell commands directly. `cfg.tools.sandbox_enabled`
    must be set explicitly: on a bare MagicMock it is a truthy Mock, which
    silently routes the command through Docker."""
    from friday.tools import ToolRegistry

    cfg = MagicMock()
    cfg._root = str(tmp_path / "backend")
    cfg.tools.sandbox_dir = str(tmp_path / "sandbox")
    cfg.tools.sandbox_enabled = False
    cfg.tools.shell_timeout = 30
    cfg.tools.shell_output_limit = 6000
    return ToolRegistry(cfg)


def test_a_failed_command_with_no_output_no_longer_says_done(tmp_path):
    """"done" was the exact word that made the model claim success."""
    reg = _shell_registry(tmp_path)

    result = reg._run_shell(command="exit 3")

    assert "done" not in result
    assert result.startswith("[exit 3]")
    assert Brain._looks_like_tool_error(result), (
        "a failed command must reach the Brain as a failure"
    )


def test_a_successful_command_with_no_output_still_says_done(tmp_path):
    reg = _shell_registry(tmp_path)

    result = reg._run_shell(command="true")

    assert result == "done (no output)."
    assert not Brain._looks_like_tool_error(result)


def test_repeated_shell_failures_now_break_the_tool_loop():
    """Previously these were invisible, so the error budget never engaged."""
    from test_brain_turn_loop import _StubBrain, _StubTools, _tool_round

    tools = _StubTools({"run_shell": "[exit 127] command not found"})
    rounds = [_tool_round("run_shell", {"command": "a"}),
              _tool_round("run_shell", {"command": "b"}),
              {"role": "assistant", "content": "unreachable"}]
    brain = _StubBrain(tools, rounds)

    brain.respond("do the thing")

    assert len(tools.calls) == 2, "the loop should stop after the error budget"


def test_a_failed_shell_command_does_not_get_a_success_fallback():
    from friday.brain import _TOOL_DONE_FALLBACKS, _TOOL_ERROR_FALLBACKS
    from test_brain_turn_loop import _StubBrain, _StubTools, _tool_round

    tools = _StubTools({"run_shell": "[exit 1] failed (no output)."})
    rounds = [_tool_round("run_shell", {"command": "x"}),
              {"role": "assistant", "content": ""}]
    brain = _StubBrain(tools, rounds)

    out = brain.respond("run x")

    assert out.speech_text in _TOOL_ERROR_FALLBACKS
    assert out.speech_text not in _TOOL_DONE_FALLBACKS
