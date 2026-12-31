"""tests/kernel/test_cancellation.py

Unit tests for process registration, manual cancellation, and Redis emergency
channel subscriptions.
"""
from __future__ import annotations

import os
import signal
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR / "backend"))
sys.path.insert(0, str(ROOT_DIR))

from friday_core.kernel.runtime import ExecutionKernel


class DummyProcess:
    def __init__(self, pid=99999):
        self.pid = pid
        self.killed = False

    def kill(self):
        self.killed = True


def test_kernel_process_registration():
    # Setup dummy kernel
    mock_tools = MagicMock()
    mock_tools.schemas.return_value = []
    
    kernel = ExecutionKernel(tools=mock_tools)
    
    p1 = DummyProcess(101)
    p2 = DummyProcess(102)
    
    # 1. Register processes
    kernel.register_process("run_abc", p1)
    kernel.register_process("run_abc", p2)
    
    assert "run_abc" in kernel._cancellations
    assert p1 in kernel._cancellations["run_abc"]
    assert p2 in kernel._cancellations["run_abc"]

    # 2. Unregister one
    kernel.unregister_process("run_abc", p1)
    assert p1 not in kernel._cancellations["run_abc"]
    assert p2 in kernel._cancellations["run_abc"]

    # 3. Unregister last (removes run key)
    kernel.unregister_process("run_abc", p2)
    assert "run_abc" not in kernel._cancellations


def test_kernel_cancel_run():
    mock_tools = MagicMock()
    mock_tools.schemas.return_value = []
    kernel = ExecutionKernel(tools=mock_tools)

    p = DummyProcess(500)
    kernel.register_process("run_xyz", p)

    # Mock os.killpg and os.getpgid to prevent throwing on Windows/non-owned process
    with patch("os.killpg") as mock_killpg, patch("os.getpgid") as mock_getpgid:
        mock_getpgid.return_value = 500
        kernel.cancel_run("run_xyz")
        
        # Verify it terminated the process
        assert p.killed or mock_killpg.called
        assert "run_xyz" not in kernel._cancellations


def test_kernel_emergency_cancel_all():
    # Deliberately synchronous, matching its two siblings: nothing in the body
    # needs to await anything. It used to be `async def ... @pytest.mark.anyio`
    # with no fixture backing that marker anywhere in the suite — vestigial.
    #
    # CRITICAL: unlike test_kernel_cancel_run above, this test previously did
    # NOT mock os.killpg/os.getpgid before calling cancel_all_runs(). That
    # method calls the REAL os.killpg(os.getpgid(p.pid), signal.SIGKILL) for
    # every registered "process" — and DummyProcess.pid is just a small int
    # (601, 602) with no relation to a real process. On this machine PID 601
    # happened to belong to a real kernel worker thread whose process group is
    # 0 — and per POSIX, killpg(0, sig) means "signal MY OWN process group".
    # The unmocked test was silently SIGKILLing the entire pytest process
    # group (and the wrapping shell) instead of raising or failing — it looked
    # exactly like a hang from the outside, but it was pytest+shell aborting
    # via a real signal. Always mock killpg/getpgid before exercising this path.
    mock_tools = MagicMock()
    mock_tools.schemas.return_value = []
    kernel = ExecutionKernel(tools=mock_tools)

    p1 = DummyProcess(601)
    p2 = DummyProcess(602)

    kernel.register_process("run_1", p1)
    kernel.register_process("run_2", p2)

    with patch("os.killpg") as mock_killpg, patch("os.getpgid") as mock_getpgid:
        mock_getpgid.side_effect = lambda pid: pid  # arbitrary stable fake pgid
        kernel.cancel_all_runs()

        assert mock_killpg.call_count == 2, "both registered processes should be signalled"

    assert not kernel._cancellations


def test_kernel_wires_on_timeout_to_cancel_run_end_to_end(monkeypatch):
    """Full integration: a step whose tool takes longer than the kernel's
    hard wall-clock timeout must have cancel_run() actually invoked against
    the matching run_id — otherwise a reported "timed out" is a lie: the
    real (registered) process keeps running completely unsupervised for
    however much longer the TOOL's own internal timeout allows (e.g.
    run_shell's shell_timeout, configurable up to 30 minutes, vs. the
    kernel's flat 120s for R3)."""
    import threading
    monkeypatch.setenv("FRIDAY_KERNEL_MODE", "enforce")

    # R3's normal 120s compiled timeout would make this test take minutes —
    # shrink it to 1s so the timeout actually fires quickly.
    import friday_core.kernel.compiler as compiler_mod
    monkeypatch.setitem(compiler_mod._RISK_TIMEOUT, "R3", 1)

    cfg = MagicMock()
    cfg._root = str(ROOT_DIR)
    cfg.tools.confirm_r2 = True
    cfg.tools.auto_approve_r3 = True  # skip the confirmation gate; testing timeout/cancel, not approval
    cfg.tools.sandbox_dir = "~/friday-sandbox"

    from friday.tools import ToolRegistry
    from friday_core.kernel.models import TurnContext

    registry = ToolRegistry(cfg)
    fake_process = DummyProcess(pid=777)
    registered = threading.Event()

    def slow_tool(command=None, **kwargs):
        run_id = getattr(registry, "current_run_id", None)
        kernel_ref = getattr(registry, "kernel", None)
        if kernel_ref and run_id:
            kernel_ref.register_process(run_id, fake_process)
            registered.set()
        time.sleep(5)  # much longer than the 1s step timeout above
        return "done"

    existing_schema, _ = registry._tools["run_shell"]
    registry._tools["run_shell"] = (existing_schema, slow_tool)

    kernel = ExecutionKernel(tools=registry, cfg=cfg)

    with patch("os.killpg") as mock_killpg, patch("os.getpgid") as mock_getpgid:
        mock_getpgid.return_value = 12345
        result = kernel.execute_tool_sync(
            tool="run_shell", arguments={"command": "sleep 5"},
            context=TurnContext(source="pc", user_text=""),
        )

        assert "timed out" in result.lower(), result
        assert registered.wait(timeout=2.0), "the fake process was never registered"
        mock_killpg.assert_called_once_with(12345, signal.SIGKILL)


def test_cancel_run_never_sends_a_real_signal_without_mocking():
    """Guard against the exact incident above recurring for any run_id/pid.

    Whatever DummyProcess.pid is set to, the kernel must go through
    os.killpg/os.getpgid — verifying that lets a test mock them safely. If a
    future change makes cancel_run bypass those (e.g. call p.kill() directly
    for "trusted" objects) this test stops being meaningful and should be
    revisited, but it must never be deleted without an equivalent safeguard.
    """
    mock_tools = MagicMock()
    mock_tools.schemas.return_value = []
    kernel = ExecutionKernel(tools=mock_tools)

    p = DummyProcess(pid=601)  # the exact PID that caused the real incident
    kernel.register_process("run_guard", p)

    with patch("os.killpg") as mock_killpg, patch("os.getpgid") as mock_getpgid:
        mock_getpgid.return_value = 12345
        kernel.cancel_run("run_guard")
        mock_getpgid.assert_called_once_with(601)
        mock_killpg.assert_called_once_with(12345, signal.SIGKILL)
