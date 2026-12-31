from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

# Add backend and workspace root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR / "backend"))
sys.path.append(str(ROOT_DIR))

import pytest
from friday.tools import ToolRegistry
from friday.coder import Coder


def test_docker_sandbox_hardening_flags():
    # Setup mock configuration
    cfg = MagicMock()
    cfg._root = str(ROOT_DIR)
    cfg.tools.sandbox_enabled = True
    cfg.tools.sandbox_image = "python:3.11-slim"
    cfg.tools.sandbox_network = "none"
    cfg.tools.shell_timeout = 240
    cfg.tools.shell_output_limit = 6000
    cfg.tools.sandbox_dir = str(ROOT_DIR / "sandbox")
    
    t = ToolRegistry(cfg, MagicMock())
    
    # Mock subprocess.Popen to verify built command
    with patch("subprocess.Popen") as mock_popen, patch("shutil.which", return_value=True):
        mock_process = MagicMock()
        mock_process.communicate.return_value = ("test success", "")
        mock_process.returncode = 0
        mock_popen.return_value = mock_process
        
        t._run_shell("echo 'hello world'")
        
        # Verify the subprocess Popen command structure
        args, kwargs = mock_popen.call_args
        cmd_str = args[0]
        assert "--cap-drop=ALL" in cmd_str
        assert "--security-opt=no-new-privileges" in cmd_str
        assert "--network=none" in cmd_str


def _make_coder(sandbox_dir: Path) -> Coder:
    cfg = MagicMock()
    cfg._root = str(ROOT_DIR)
    cfg.llm.host = "http://localhost:11434"
    cfg.llm.model = "gpt-oss:20b"
    cfg.tools.sandbox_dir = str(sandbox_dir)
    sandbox_dir.mkdir(parents=True, exist_ok=True)
    return Coder(cfg)


def test_coder_does_not_create_a_worktree_for_an_ad_hoc_task_with_no_project(tmp_path):
    """This USED to be inverted: any code_task with no project created a real
    branch + git worktree inside the FRIDAY repo itself — so every casual
    'write me a quick script' favor left a stray 'task-<slug>' branch behind
    in the user's own dev repo. Ad-hoc tasks must get a plain scratch
    directory instead; no git commands at all."""
    coder = _make_coder(tmp_path / "sandbox")

    with patch("subprocess.run") as mock_run, patch.object(coder, "_llm") as mock_llm:
        mock_llm.return_value = ('{"plan": "test plan", "files": [{"path": "test_file.py", '
                                 '"content": "print(1)"}], "test_cmd": "python test_file.py"}')
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        coder.run("fix task", project="")

        calls = [c[0][0] for c in mock_run.call_args_list if isinstance(c[0][0], str)]
        assert not any("git worktree" in call for call in calls), (
            "an ad-hoc task with no project must not touch git at all"
        )
        assert not any("git branch" in call for call in calls)


def test_coder_creates_a_worktree_only_when_explicitly_asked_for_the_self_repo(tmp_path):
    """Explicitly naming this repo ("friday") is still how you get a
    reviewable branch for BAYMAX working on her own source — just not the
    silent default for unrelated one-off scripts."""
    coder = _make_coder(tmp_path / "sandbox")

    with patch("subprocess.run") as mock_run, patch.object(coder, "_llm") as mock_llm:
        mock_llm.return_value = ('{"plan": "test plan", "files": [{"path": "test_file.py", '
                                 '"content": "print(1)"}], "test_cmd": "python test_file.py"}')
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        coder.run("fix task", project="friday")

        calls = [c[0][0] for c in mock_run.call_args_list if isinstance(c[0][0], str)]
        assert any("git worktree add" in call for call in calls)
        assert any("git worktree prune" in call for call in calls)


@pytest.mark.parametrize("alias", ["friday", "BAYMAX", "project-friday", "self", "This Project"])
def test_coder_recognizes_self_repo_aliases_case_insensitively(alias):
    from friday.coder import Coder as CoderClass

    assert alias.strip().lower() in CoderClass._SELF_REPO_ALIASES
