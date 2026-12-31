"""The vault watchdog must never prevent FRIDAY from starting."""
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch
ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "backend"))
from friday.memory import Memory

def _memory(tmp_path):
    m = object.__new__(Memory)
    m.vault = tmp_path
    m._skip_dirs = {".chroma"}
    m._is_indexable = lambda p: True
    m._is_recent_self_write = lambda p: False
    m._index_file = lambda p: 0
    m._delete_file = lambda p: None
    return m

def test_inotify_exhaustion_does_not_prevent_startup(tmp_path, capsys):
    """The exact failure that stopped the backend booting: 84 of 128 inotify
    instances in use, and the ENTIRE assistant refused to start because it
    could not watch a folder for convenience."""
    m = _memory(tmp_path)
    with patch("watchdog.observers.Observer") as Obs:
        Obs.return_value.start.side_effect = OSError(28, "inotify watch limit reached")
        m._start_watchdog()          # must not raise
    assert m._observer is None
    out = capsys.readouterr().out
    assert "watchdog unavailable" in out
    assert "reconcile" in out, "must say how freshness is still maintained"

def test_a_working_watchdog_is_still_started(tmp_path):
    m = _memory(tmp_path)
    with patch("watchdog.observers.Observer") as Obs:
        m._start_watchdog()
    assert m._observer is not None
    Obs.return_value.start.assert_called_once()

def test_any_other_failure_also_degrades_rather_than_crashing(tmp_path):
    m = _memory(tmp_path)
    with patch("watchdog.observers.Observer") as Obs:
        Obs.return_value.schedule.side_effect = RuntimeError("something else")
        m._start_watchdog()
    assert m._observer is None
