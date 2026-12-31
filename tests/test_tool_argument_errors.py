"""A wrong argument name must be recoverable.

Live (logs/live-fixed.log, 2026-08-16): boss asked for a reminder to drink
water in a minute. She called

    set_reminder(title="drink water", message="time for a quick drink",
                 at="in 1 minute", repeat=None)

but the parameter is `text`. The dispatcher drops unknown keys, so `text` was
simply absent and the call died on a raw Python TypeError:

    tool set_reminder failed: ToolRegistry._set_reminder() missing 1 required
    positional argument: 'text'

She reported the tool as unavailable and never retried. The reminder was
never set. Nothing in that message told her the name she should have used.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "backend"))


class _Reg:
    """Just the dispatch fragment under test, with the real signature logic."""

    @staticmethod
    def _invoke(fn, args):
        import inspect
        sig = inspect.signature(fn)
        has_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD
                         for p in sig.parameters.values())
        valid_args = ({k: v for k, v in (args or {}).items() if k in sig.parameters}
                      if not has_kwargs else args or {})
        missing = [
            pname for pname, param in sig.parameters.items()
            if pname != "self"
            and param.default is inspect.Parameter.empty
            and param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD,
                               inspect.Parameter.KEYWORD_ONLY)
            and pname not in valid_args
        ]
        return missing, valid_args


def _set_reminder(text: str, at: str, repeat: str = "once") -> str:
    return f"ok: {text} at {at} ({repeat})"


def test_the_real_call_from_the_log_is_detected_as_missing_text():
    missing, _ = _Reg._invoke(_set_reminder, {
        "title": "drink water", "message": "time for a quick drink",
        "at": "in 1 minute", "repeat": None})
    assert missing == ["text"]


def test_a_correct_call_is_not_flagged():
    missing, valid = _Reg._invoke(_set_reminder,
                                  {"text": "drink water", "at": "+1m"})
    assert missing == []
    assert _set_reminder(**valid) == "ok: drink water at +1m (once)"


def test_optional_parameters_are_not_reported_missing():
    missing, _ = _Reg._invoke(_set_reminder, {"text": "x", "at": "+1m"})
    assert "repeat" not in missing


# ── the message she actually receives ──────────────────────────────────────

def test_the_error_names_the_parameter_she_should_have_used():
    src = (ROOT / "backend" / "friday" / "tools.py").read_text()
    body = src[src.index("def _invoke() -> str:"):]
    body = body[:body.index("# Long jobs detach")]

    assert "needs" in body
    assert "call it again with" in body
    assert "it takes:" in body
    # and it must say what it threw away, or she cannot tell why her
    # arguments vanished
    assert "ignored:" in body


def test_the_guard_runs_before_the_call_not_after_the_traceback():
    src = (ROOT / "backend" / "friday" / "tools.py").read_text()
    body = src[src.index("def _invoke() -> str:"):]
    body = body[:body.index("# Long jobs detach")]

    assert body.index("if missing:") < body.index("return str(fn(**valid_args))")
