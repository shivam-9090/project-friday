from __future__ import annotations

import sys
from pathlib import Path

# Add backend and workspace root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))
sys.path.append(str(ROOT_DIR))

import pytest
from friday_core.security import NightOpsPolicy


def test_nightops_policy_actions():
    allowed_workspaces = ["/home/you/project-friday"]
    allowed_caps = ["read_files", "run_tests"]
    forbidden_caps = ["github_push", "sudo"]

    policy = NightOpsPolicy(allowed_workspaces, allowed_caps, forbidden_caps)

    # 1. Allowed actions
    assert policy.is_action_allowed("read_files") is True
    assert policy.is_action_allowed("run_tests") is True

    # 2. Forbidden actions
    assert policy.is_action_allowed("sudo") is False
    assert policy.is_action_allowed("github_push") is False

    # 3. Always blocked action check
    assert policy.is_action_allowed("production_deploy") is False
    assert policy.is_action_allowed("cloud_billing_change") is False

    # 4. Unknown action check
    assert policy.is_action_allowed("write_files") is False


def test_nightops_policy_paths():
    allowed_workspaces = ["/home/you/project-friday"]
    allowed_caps = ["read_files"]
    forbidden_caps = []

    policy = NightOpsPolicy(allowed_workspaces, allowed_caps, forbidden_caps)

    # 1. Valid workspace sub-paths
    assert policy.is_path_safe("/home/you/project-friday/frontend/main.py") is True
    assert policy.is_path_safe("/home/you/project-friday/tests") is True
    assert policy.is_path_safe("/home/you/project-friday") is True

    # 2. Invalid paths outside workspace
    assert policy.is_path_safe("/etc/passwd") is False
    assert policy.is_path_safe("/home/you") is False
    assert policy.is_path_safe("/home/you/.bashrc") is False
