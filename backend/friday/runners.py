from __future__ import annotations

import subprocess
import shutil
import re
import os
from pathlib import Path
from typing import Optional, Tuple


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (s or "").lower()).strip("-")[:40] or "task"


class GitWorktreeManager:
    """Manages creation, execution, and cleanup of isolated Git worktrees for coding tasks."""

    def __init__(self, sandbox_dir: str = "~/friday-sandbox"):
        self.sandbox_dir = Path(sandbox_dir).expanduser().resolve()
        self.sandbox_dir.mkdir(parents=True, exist_ok=True)

    def create_worktree(self, workspace_path: str, task_title: str) -> Tuple[str, str]:
        """Creates an isolated git worktree and checks out a new branch."""
        workspace = Path(workspace_path).resolve()
        if not (workspace / ".git").exists():
            # Not a git repository, fallback to copying files or using directory directly
            proj_dir = self.sandbox_dir / f"nightops-{_slug(task_title)}"
            proj_dir.mkdir(parents=True, exist_ok=True)
            return str(proj_dir), ""

        branch_name = f"night/ops/{_slug(task_title)}"
        proj_dir = self.sandbox_dir / f"nightops-wt-{_slug(task_title)}"

        # Prune existing stale worktrees
        subprocess.run("git worktree prune", shell=True, cwd=str(workspace), capture_output=True)

        if proj_dir.exists():
            try:
                shutil.rmtree(proj_dir)
            except Exception:
                pass

        # Check if local branch already exists, delete if it does
        subprocess.run(f"git branch -D {branch_name}", shell=True, cwd=str(workspace), capture_output=True)

        # Create worktree
        cmd = f"git worktree add -b {branch_name} {str(proj_dir)}"
        res = subprocess.run(cmd, shell=True, cwd=str(workspace), capture_output=True, text=True)
        if res.returncode != 0:
            # Fallback to copy if git worktree fails
            proj_dir.mkdir(parents=True, exist_ok=True)
            return str(proj_dir), ""

        return str(proj_dir), branch_name

    def remove_worktree(self, workspace_path: str, worktree_path: str, branch_name: str) -> bool:
        """Removes the worktree and prunes git references."""
        workspace = Path(workspace_path).resolve()
        worktree = Path(worktree_path).resolve()

        if not worktree.exists():
            return False

        # Remove files
        try:
            shutil.rmtree(worktree)
        except Exception:
            pass

        if (workspace / ".git").exists():
            subprocess.run("git worktree prune", shell=True, cwd=str(workspace), capture_output=True)
            if branch_name:
                subprocess.run(f"git branch -D {branch_name}", shell=True, cwd=str(workspace), capture_output=True)
            return True

        return False


class DevServiceHealthGuardian:
    """Monitors system services and safely executes playbook restarts when health checks fail."""

    def __init__(self, playbooks: Optional[dict] = None):
        self.playbooks = playbooks or {
            "redis": {
                "check": "redis-cli ping",
                "restart": "systemctl restart redis",
                "max_restarts": 2
            },
            "postgres": {
                "check": "pg_isready",
                "restart": "systemctl restart postgresql",
                "max_restarts": 2
            }
        }
        self.restart_counts = {}

    def check_service_health(self, service_name: str) -> bool:
        """Runs the registered health check command for a service."""
        if service_name not in self.playbooks:
            return True
        cmd = self.playbooks[service_name]["check"]
        res = subprocess.run(cmd, shell=True, capture_output=True)
        return res.returncode == 0

    def restart_service(self, service_name: str) -> Tuple[bool, str]:
        """Safely restarts a service using the playbook restart command, respecting restart budgets."""
        if service_name not in self.playbooks:
            return False, f"Service '{service_name}' has no defined playbook"

        playbook = self.playbooks[service_name]
        current_count = self.restart_counts.get(service_name, 0)
        if current_count >= playbook["max_restarts"]:
            return False, f"Restart budget exceeded for service '{service_name}' ({current_count}/{playbook['max_restarts']})"

        restart_cmd = playbook["restart"]
        res = subprocess.run(restart_cmd, shell=True, capture_output=True, text=True)
        self.restart_counts[service_name] = current_count + 1

        if res.returncode == 0:
            return True, f"Service '{service_name}' successfully restarted via '{restart_cmd}'"
        else:
            return False, f"Restart command failed for '{service_name}': {res.stderr}"
