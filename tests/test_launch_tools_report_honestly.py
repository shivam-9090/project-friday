"""The "tools just fake work — nothing really opens" bug, reported live.

`subprocess.Popen` only raises when the binary itself cannot be exec'd. A
launcher that STARTED and then failed raises nothing, so `_open_app` /
`_open_url` returned "opened X." unconditionally. Verified against the real
system before fixing:

    xdg-open totally-not-a-real-app-xyz  -> Popen fine, actual exit code 4
    ls /nope/definitely/missing          -> Popen fine, actual exit code 2
    webbrowser.open(url)                 -> returns a bool, was discarded

That string is not just shown to the user, it is fed back to the MODEL as
the tool result — so the model was told the action succeeded and confidently
told the user so too. Nothing had opened.

Fix: watch the spawned process for a short grace window and report what
actually happened. Still-running after the window = a GUI app that stayed
up = success.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))

from friday.tools import ToolRegistry  # noqa: E402


def _registry(tmp_path):
    cfg = MagicMock()
    cfg._root = str(tmp_path / "backend")
    cfg.tools.sandbox_dir = str(tmp_path / "sandbox")
    return ToolRegistry(cfg)


# ── _launch_and_verify, the shared primitive ────────────────────────────────

def test_a_launcher_that_exits_nonzero_is_reported_as_a_failure():
    """The exact xdg-open-exits-4 case."""
    ok, detail = ToolRegistry._launch_and_verify(
        [sys.executable, "-c", "import sys; sys.stderr.write('boom\\n'); sys.exit(4)"])

    assert ok is False
    assert "boom" in detail


def test_a_launcher_that_exits_cleanly_is_a_success():
    ok, detail = ToolRegistry._launch_and_verify([sys.executable, "-c", "pass"])

    assert ok is True
    assert detail == ""


def test_a_long_running_app_that_stays_up_is_a_success():
    """A real GUI app never exits during the grace window — that must read as
    success, not as "still unknown"."""
    ok, _ = ToolRegistry._launch_and_verify(
        [sys.executable, "-c", "import time; time.sleep(30)"])

    assert ok is True


def test_a_binary_that_cannot_be_execed_is_a_failure():
    ok, detail = ToolRegistry._launch_and_verify(["definitely-not-a-real-binary-xyz"])

    assert ok is False
    assert detail


def test_stderr_is_not_a_pipe_so_a_chatty_app_cannot_deadlock():
    """A PIPE nobody drains fills its 64KB buffer and hangs the child. This
    writes ~200KB to stderr and keeps running; it must not hang us."""
    ok, _ = ToolRegistry._launch_and_verify([
        sys.executable, "-c",
        "import sys,time; sys.stderr.write('x'*200000); sys.stderr.flush(); time.sleep(5)",
    ])

    assert ok is True


# ── _open_url ───────────────────────────────────────────────────────────────

def test_open_url_reports_failure_when_the_browser_never_opened(tmp_path):
    """webbrowser.open() returning False means it found nothing to open the
    URL with — that bool was previously discarded."""
    reg = _registry(tmp_path)
    with patch("friday.tools.open_in_browser", return_value=(False, "exit code 4")):
        result = reg._open_url("https://youtube.com")

    assert "could not open" in result
    assert "exit code 4" in result


def test_open_url_succeeds_when_the_browser_takes_it(tmp_path):
    reg = _registry(tmp_path)
    with patch("friday.tools.open_in_browser", return_value=(True, "")):
        assert reg._open_url("https://youtube.com") == "opened https://youtube.com"


def test_open_in_browser_falls_back_to_xdg_open_when_webbrowser_declines(tmp_path):
    """The fallback itself, tested where it now lives."""
    from friday import launch

    with patch("friday.launch.webbrowser.open", return_value=False), \
         patch("friday.launch.launch_and_verify", return_value=(True, "")) as verify:
        ok, _ = launch.open_in_browser("https://youtube.com")

    assert ok is True
    assert verify.call_args.args[0] == ["xdg-open", "https://youtube.com"]


def test_open_in_browser_short_circuits_when_webbrowser_succeeds():
    from friday import launch

    with patch("friday.launch.webbrowser.open", return_value=True), \
         patch("friday.launch.launch_and_verify") as verify:
        ok, detail = launch.open_in_browser("https://youtube.com")

    assert (ok, detail) == (True, "")
    verify.assert_not_called()


# ── _open_app ───────────────────────────────────────────────────────────────

def test_open_app_reports_failure_when_every_launcher_fails(tmp_path):
    """The headline bug: an app that does not exist must NOT come back as
    'opened spotify.' — that is what made the model claim success."""
    reg = _registry(tmp_path)
    with patch.object(ToolRegistry, "_launch_and_verify",
                      return_value=(False, "no such application")):
        result = reg._open_app("spotify")

    assert "could not open spotify" in result
    assert "no such application" in result
    assert not result.startswith("opened")


def test_open_app_succeeds_on_the_first_working_launcher(tmp_path):
    reg = _registry(tmp_path)
    with patch.object(ToolRegistry, "_launch_and_verify", return_value=(True, "")) as launch:
        assert reg._open_app("firefox") == "opened firefox."

    assert launch.call_count == 1, "must not keep launching after one succeeded"


def test_open_app_tries_xdg_open_after_the_bare_binary_fails(tmp_path):
    reg = _registry(tmp_path)
    outcomes = [(False, "not found"), (True, "")]
    with patch.object(ToolRegistry, "_launch_and_verify",
                      side_effect=outcomes) as launch:
        assert reg._open_app("spotify") == "opened spotify."

    assert [c.args[0] for c in launch.call_args_list] == [["spotify"], ["xdg-open", "spotify"]]


def test_open_app_routes_a_url_straight_to_xdg_open(tmp_path):
    reg = _registry(tmp_path)
    with patch.object(ToolRegistry, "_launch_and_verify", return_value=(True, "")) as launch:
        reg._open_app("https://youtube.com")

    assert launch.call_args.args[0] == ["xdg-open", "https://youtube.com"]


def test_open_app_still_rejects_an_empty_name(tmp_path):
    assert _registry(tmp_path)._open_app("  ") == "no app or URL specified."


def test_a_failed_open_reads_as_a_tool_error_to_the_brain(tmp_path):
    """End-to-end intent: the honest failure string must trip the Brain's
    tool-error heuristic, so the turn uses an error fallback instead of
    claiming success."""
    from friday.brain import Brain

    reg = _registry(tmp_path)
    with patch.object(ToolRegistry, "_launch_and_verify", return_value=(False, "exit code 4")):
        result = reg._open_app("spotify")

    assert Brain._looks_like_tool_error(result)


# ── youtube.play — the exact "open youtube" case from the live report ────────

def test_youtube_play_reports_failure_when_the_browser_never_opened():
    """`play()` discarded webbrowser.open()'s bool too, so 'playing X on
    youtube' was said whether or not anything opened."""
    from friday import youtube

    with patch("friday.youtube.open_in_browser", return_value=(False, "exit code 4")), \
         patch("friday.youtube.search", return_value=[
             {"url": "https://youtu.be/abc", "title": "Some Song"}]):
        result = youtube.play("some song")

    assert "could not open youtube" in result
    assert "playing" not in result


def test_youtube_play_still_confirms_a_real_open():
    from friday import youtube

    with patch("friday.youtube.open_in_browser", return_value=(True, "")), \
         patch("friday.youtube.search", return_value=[
             {"url": "https://youtu.be/abc", "title": "Some Song"}]):
        result = youtube.play("some song")

    assert result == 'playing "Some Song" on youtube'


def test_youtube_play_passes_a_direct_url_straight_through():
    from friday import youtube

    with patch("friday.youtube.open_in_browser", return_value=(True, "")) as opener:
        youtube.play("https://youtu.be/xyz")

    assert opener.call_args.args[0] == "https://youtu.be/xyz"


def test_tools_and_youtube_share_one_launcher_implementation():
    """Guard the dedup — two copies of 'did it really open?' drifting apart
    is how the weaker one ends up being the one that runs (cf. the two STT
    engines)."""
    from friday import launch, tools, youtube

    assert youtube.open_in_browser is launch.open_in_browser
    assert tools.open_in_browser is launch.open_in_browser
    assert tools.launch_and_verify is launch.launch_and_verify
