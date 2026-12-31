"""Never claim the brain is "resident in vram" without checking.

The implementation now lives in friday_core.observability.doctor so that
`friday doctor` and startup report the same number — hence the patch target
below. Two copies of "is the model actually on the GPU?" drifting apart is
precisely the bug class this codebase keeps paying for.

When the GPU is already full — another training/eval job, a second model, a
stale process — ollama does NOT error. It silently loads the overflow layers
into system RAM and runs them on the CPU. Replies just get several times
slower.

Measured on this machine while an unrelated eval job held 21.8GB of VRAM:

    gpt-oss:20b: total 14.0GB, in VRAM 8.2GB (58%) -> CPU offload 42%
    turn latency: ~9s  ->  50s+, or no reply at all within 75s

Meanwhile startup logged the flat, unconditional claim
"[warmup] brain resident in vram". Same bug class as the launch tools and
the "done" shell result: reporting success without checking. Being able to
say "the GPU is busy" is the difference between a known cause and the user
concluding the assistant is broken.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))

from friday.brain import Brain  # noqa: E402


def _brain():
    b = object.__new__(Brain)
    b.host = "http://stub"
    b.model = "gpt-oss:20b"
    return b


def _ps(payload):
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = payload
    return patch("friday_core.observability.doctor.requests.get", return_value=resp)


def test_residency_reports_the_real_split():
    """The exact numbers observed live."""
    with _ps({"models": [{"name": "gpt-oss:20b", "size": 14000000000,
                          "size_vram": 8200000000}]}):
        vram, total = _brain().vram_residency()

    assert round(100 * vram / total) == 59  # 8.2/14.0 -> CPU offload ~41%


def test_a_fully_resident_model_reads_as_100_percent():
    with _ps({"models": [{"name": "gpt-oss:20b", "size": 14000000000,
                          "size_vram": 14000000000}]}):
        vram, total = _brain().vram_residency()

    assert vram == total


def test_an_unlisted_model_is_unknown_not_a_false_claim():
    with _ps({"models": [{"name": "some-other-model", "size": 1, "size_vram": 1}]}):
        assert _brain().vram_residency() is None


def test_no_models_loaded_is_unknown():
    with _ps({"models": []}):
        assert _brain().vram_residency() is None


def test_a_zero_size_entry_is_unknown_rather_than_a_divide_by_zero():
    with _ps({"models": [{"name": "gpt-oss:20b", "size": 0, "size_vram": 0}]}):
        assert _brain().vram_residency() is None


def test_an_unreachable_ollama_never_raises():
    """Warmup diagnostics must never take the assistant down."""
    with patch("friday_core.observability.doctor.requests.get", side_effect=OSError("connection refused")):
        assert _brain().vram_residency() is None


def test_the_model_key_is_also_matched():
    """ollama /api/ps has used both `name` and `model` keys."""
    with _ps({"models": [{"model": "gpt-oss:20b", "size": 100, "size_vram": 50}]}):
        assert _brain().vram_residency() == (50, 100)
