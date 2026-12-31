"""A voice download that breaks off must not look finished on the next start."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import requests

sys.path.append(str(Path(__file__).resolve().parent.parent / "backend"))

from friday import tts  # noqa: E402


class _Reply:
    def __init__(self, chunks, length):
        self.chunks, self.headers = chunks, {"content-length": str(length)}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size):
        for chunk in self.chunks:
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk


def test_a_complete_download_is_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(requests, "get", lambda *a, **k: _Reply([b"abc", b"def"], 6))
    tts._download("https://x/voice.bin", tmp_path / "voice.bin")
    assert (tmp_path / "voice.bin").read_bytes() == b"abcdef"


@pytest.mark.parametrize("chunks", [[b"abc"], [b"abc", requests.ConnectionError("lost")]])
def test_a_broken_download_leaves_nothing_behind(tmp_path, monkeypatch, chunks):
    monkeypatch.setattr(requests, "get", lambda *a, **k: _Reply(chunks, 6))
    with pytest.raises(OSError):
        tts._download("https://x/voice.bin", tmp_path / "voice.bin")
    assert list(tmp_path.iterdir()) == []
