from __future__ import annotations

import sys
import shutil
import subprocess
from pathlib import Path

# Add backend and workspace root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))
sys.path.append(str(ROOT_DIR))

import pytest
from friday.runners import GitWorktreeManager, DevServiceHealthGuardian


def test_git_worktree_manager_fallback():
    # Verify fallback when workspace has no .git folder
    temp_dir = ROOT_DIR / "sandbox" / "temp-no-git"
    temp_dir.mkdir(parents=True, exist_ok=True)

    manager = GitWorktreeManager(sandbox_dir=str(ROOT_DIR / "sandbox" / "test-worktrees"))
    proj_path, branch = manager.create_worktree(str(temp_dir), "No Git Test Task")

    assert proj_path is not None
    assert Path(proj_path).exists()
    assert branch == ""

    # Cleanup
    shutil.rmtree(temp_dir)
    manager.remove_worktree(str(temp_dir), proj_path, branch)


def test_dev_service_health_guardian():
    mock_playbooks = {
        "dummy_healthy": {
            "check": "true",
            "restart": "true",
            "max_restarts": 2
        },
        "dummy_unhealthy": {
            "check": "false",
            "restart": "true",
            "max_restarts": 1
        },
        "dummy_failing_restart": {
            "check": "false",
            "restart": "false",
            "max_restarts": 2
        }
    }

    guardian = DevServiceHealthGuardian(playbooks=mock_playbooks)

    # 1. Healthy service check
    assert guardian.check_service_health("dummy_healthy") is True

    # 2. Unhealthy service check
    assert guardian.check_service_health("dummy_unhealthy") is False

    # 3. Safe restart execution
    success, msg = guardian.restart_service("dummy_unhealthy")
    assert success is True
    assert "successfully restarted" in msg

    # 4. Restart budget check (exceeding budget)
    success, msg = guardian.restart_service("dummy_unhealthy")
    assert success is False
    assert "budget exceeded" in msg

    # 5. Failing restart check
    success, msg = guardian.restart_service("dummy_failing_restart")
    assert success is False
    assert "Restart command failed" in msg
