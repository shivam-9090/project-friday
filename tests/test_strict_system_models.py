"""Some models only accept a system message at the start of the chat.

FRIDAY adds small system notes after the history on every turn. With such a
model ollama answered HTTP 400 each time and the user only ever heard "say it
again?". These tests pin the recovery.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "backend"))

from friday import brain as brain_mod  # noqa: E402
from friday.brain import Brain  # noqa: E402

REFUSAL = "Jinja Exception: System message must be at the beginning."


class _Resp:
    def __init__(self, status, text=""):
        self.status_code, self.text = status, text


def _brain():
    b = object.__new__(Brain)
    b.host = "http://ollama.invalid"
    return b


def _messages():
    return [
        {"role": "system", "content": "you are friday"},
        {"role": "user", "content": "hi"},
        {"role": "system", "content": "it is monday"},
        {"role": "user", "content": "what day is it?"},
    ]


def test_strict_model_is_retried_then_remembered(monkeypatch):
    sent = []

    def post(url, json=None, **kw):
        sent.append(json["messages"])
        late = any(m["role"] == "system" for m in json["messages"][1:])
        return _Resp(400, REFUSAL) if late else _Resp(200)

    monkeypatch.setattr(brain_mod.requests, "post", post)
    b, original = _brain(), _messages()

    assert b._post_chat({"messages": original}).status_code == 200
    assert len(sent) == 2
    assert sent[1] == [
        {"role": "system", "content": "you are friday\n\nit is monday"},
        {"role": "user", "content": "hi"},
        {"role": "user", "content": "what day is it?"},
    ]
    assert original == _messages(), "the real history must not be rewritten"

    assert b._post_chat({"messages": original}).status_code == 200
    assert len(sent) == 3, "the second turn must not pay for a refusal again"


def test_normal_model_gets_the_messages_untouched(monkeypatch):
    sent = []
    monkeypatch.setattr(brain_mod.requests, "post",
                        lambda url, json=None, **kw: sent.append(json["messages"]) or _Resp(200))
    _brain()._post_chat({"messages": _messages()})
    assert sent == [_messages()]


def test_other_refusals_are_not_retried(monkeypatch):
    calls = []
    monkeypatch.setattr(brain_mod.requests, "post",
                        lambda url, json=None, **kw: calls.append(1) or _Resp(400, "bad option"))
    assert _brain()._post_chat({"messages": _messages()}).status_code == 400
    assert len(calls) == 1
