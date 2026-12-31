"""The .deb package: an update must refresh the code and never touch what is yours."""
from __future__ import annotations

import fcntl
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
LAUNCHER = ROOT / "packaging" / "linux" / "project-friday"

pytestmark = pytest.mark.skipif(shutil.which("flock") is None, reason="needs util-linux")


class Package:
    """A tiny installed package, with scripts that only record that they ran."""

    def __init__(self, tmp: Path):
        self.share = tmp / "usr" / "share" / "project-friday"
        self.app = tmp / "home" / "project-friday"
        self.bin = tmp / "usr" / "bin" / "project-friday"
        self.bin.parent.mkdir(parents=True)
        shutil.copy(LAUNCHER, self.bin)
        # Stands in for the desktop's terminal, so a test never opens a real one.
        self.terminal = tmp / "fake" / "xdg-terminal-exec"
        self.terminal.parent.mkdir()
        self.terminal.write_text('#!/bin/sh\necho "terminal $2"\n')
        self.terminal.chmod(0o755)

    def release(self, version: str, files: dict[str, str]) -> None:
        shutil.rmtree(self.share, ignore_errors=True)
        files = {
            "uv.lock": "lock 1",
            "install.sh": '#!/bin/sh\necho "install $*" >> calls\n',
            "start-friday.sh": '#!/bin/sh\ncd "$(dirname "$0")"; echo start >> calls\n',
            "doctor.sh": '#!/bin/sh\ncd "$(dirname "$0")"; echo doctor >> calls\n',
            **files,
        }
        lines = []
        for name, text in sorted(files.items()):
            path = self.share / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            if name.endswith(".sh"):
                path.chmod(0o755)
            lines.append(f"{hashlib.sha256(text.encode()).hexdigest()} {name}\n")
        (self.share / ".package-files").write_text("".join(lines))
        (self.share / "VERSION").write_text(version + "\n")

    def run(self, *args: str) -> subprocess.CompletedProcess:
        env = {**os.environ, "PROJECT_FRIDAY_HOME": str(self.app), 
               "PATH": f"{self.terminal.parent}:/usr/bin:/bin"}
        for name in ("DISPLAY", "WAYLAND_DISPLAY", "DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR"):
            env.pop(name, None)
        return subprocess.run([self.bin, *args], env=env, text=True, capture_output=True,
                              stdin=subprocess.DEVNULL, timeout=20)

    def read(self, name: str) -> str:
        return (self.app / name).read_text()

    def write(self, name: str, text: str) -> None:
        path = self.app / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


@pytest.fixture
def package(tmp_path):
    pkg = Package(tmp_path)
    pkg.release("1.0", {"backend/a.py": "one", "backend/gone.py": "old",
                        "backend/config.yaml": "wake: friday", "persona/soul.md": "calm",
                        "skills/how.md": "v1"})
    assert pkg.run("doctor").returncode == 0
    return pkg


def test_the_first_run_copies_everything(package):
    assert package.read("backend/a.py") == "one"
    assert os.access(package.app / "doctor.sh", os.X_OK)


def test_an_update_refreshes_code_and_removes_old_files(package):
    package.release("1.1", {"backend/a.py": "two", "backend/new.py": "new",
                            "backend/config.yaml": "wake: friday", "persona/soul.md": "calm",
                            "skills/how.md": "v2"})
    package.run("doctor")
    assert package.read("backend/a.py") == "two"
    assert package.read("backend/new.py") == "new"
    assert not (package.app / "backend/gone.py").exists()
    assert package.read("skills/how.md") == "v2"      # never edited, so it may be refreshed


def test_an_update_never_touches_what_is_yours(package):
    package.write("persona/soul.md", "my own words")
    package.write("persona/memory.md", "exam is on Friday")
    package.write("vault/diary.md", "private")
    package.write(".env", "JWT_SECRET=x")
    package.write("backend/config.local.yaml", "llm: mine")
    package.release("1.1", {"backend/a.py": "two", "persona/soul.md": "brighter"})
    package.run("doctor")
    assert package.read("persona/soul.md") == "my own words"
    assert package.read("persona/memory.md") == "exam is on Friday"
    assert package.read("vault/diary.md") == "private"
    assert package.read(".env") == "JWT_SECRET=x"
    assert package.read("backend/config.local.yaml") == "llm: mine"


def test_an_edited_code_file_is_updated_but_your_copy_is_saved(package):
    package.write("backend/config.yaml", "wake: computer")
    package.release("1.1", {"backend/config.yaml": "wake: hey friday"})
    package.run("doctor")
    assert package.read("backend/config.yaml") == "wake: hey friday"
    assert package.read("backend/config.yaml.yours") == "wake: computer"


def test_starting_before_setup_opens_a_terminal_for_it(package):
    assert "terminal setup" in package.run().stdout
    assert "start" not in package.read("calls").split()


def test_starting_after_setup(package):
    package.write(".setup-done", "lock 1")
    assert package.run().returncode == 0
    assert "start" in package.read("calls")


def test_a_new_version_number_alone_does_not_ask_for_setup(package):
    lock = 'name = "project-friday"\nversion = "{}"\n\nname = "requests"\nversion = "{}"\n'
    package.write(".setup-done", lock.format("1.0", "2.0"))
    package.release("1.1", {"uv.lock": lock.format("1.1", "2.0")})
    assert "terminal" not in package.run().stdout
    assert "start" in package.read("calls").split()
    package.release("1.2", {"uv.lock": lock.format("1.2", "2.1")})
    assert "terminal setup" in package.run().stdout


def test_new_python_packages_ask_for_setup_again(package):
    package.write(".setup-done", "lock 1")
    package.release("1.1", {"uv.lock": "lock 2"})
    assert "terminal setup" in package.run().stdout
    assert "start" not in package.read("calls").split()


def test_a_second_start_says_she_is_already_running(package):
    package.write(".setup-done", "lock 1")
    with open(package.app / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result = package.run()
    assert "already running" in result.stdout
    assert "start" not in package.read("calls").split()


def test_the_package_holds_only_tracked_files():
    script = (ROOT / "packaging" / "linux" / "build-deb.sh").read_text()
    assert "git ls-files" in script
