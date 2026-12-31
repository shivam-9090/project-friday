"""Identity and path-consistency contract.

The assistant is **FRIDAY**, and so is the project/repo/python package. She was
briefly renamed BAYMAX; the name is back to FRIDAY. On-disk DATA paths
(baymax-memories/, baymax.db, baymax_notes.md) are deliberately NOT renamed —
they hold existing notes and databases, and renaming them would orphan that
data for no benefit.

Before this was pinned, three mismatches were live at once:
  * `config.yaml` said `ak_notes_dir` while `tools.py` read `friday_notes_dir`,
    so `save_document` silently ignored the configured folder;
  * the wake word was hardcoded "friday" in the orchestrator and "ak" in the
    desktop loop, so which bare name woke her depended on the code path;
  * `run_backend.sh` polled /tmp/ak_ready while the server wrote
    /tmp/friday_ready, so the launcher always hit its 120s timeout.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "backend"))


@pytest.fixture(scope="module")
def cfg():
    from friday import config
    return config.load(str(ROOT / "backend" / "config.yaml"))


# ── Identity ───────────────────────────────────────────────────────────────

def test_assistant_is_named_friday(cfg):
    assert cfg.assistant_name.strip().lower() == "friday"


def test_wake_word_is_the_assistant_name(cfg):
    """"friday" is a real, common English word, so unlike the made-up
    "baymax" ("hey bmx", "hey freddy", ...) stt transcribes it reliably —
    live logs show "hi friday" / "bye friday" coming through cleanly. So the
    wake word can go back to being her actual name."""
    assert cfg.wake_word.strip().lower() == "friday"
    assert cfg.wake_word.strip().lower() == cfg.assistant_name.strip().lower()


def test_wake_aliases_cover_the_mishearing_that_bit_us(cfg):
    """"friday" was heard as "freddy" live, and because the alias was not
    recognised the utterance was dropped entirely."""
    aliases = [str(a).lower() for a in (cfg.wake_aliases or [])]
    assert "freddy" in aliases


def test_wake_aliases_are_not_ordinary_words(cfg):
    """An alias common enough to appear in normal speech would wake her
    constantly; that is why the wake word is matched on word boundaries."""
    for alias in (cfg.wake_aliases or []):
        assert len(str(alias)) >= 5, f"{alias!r} is too short/common to be a safe alias"


def test_wake_word_is_not_hardcoded_anywhere():
    """Both turn entry points must read the configured wake word."""
    orch = (ROOT / "friday_core" / "orchestrator.py").read_text(encoding="utf-8")
    assert 'clean_text == "friday"' not in orch
    assert 'clean_text == "ak"' not in orch
    assert "getattr(self.cfg, \"wake_word\"" in orch

    assistant = (ROOT / "backend" / "friday" / "assistant.py").read_text(encoding="utf-8")
    assert '== "ak"' not in assistant
    assert '== "baymax"' not in assistant, (
        "assistant.py hardcodes the wake word; it must use self.wake"
    )


def test_soul_describes_friday():
    soul = (ROOT / "persona" / "soul.md").read_text(encoding="utf-8").lower()
    assert "friday" in soul
    assert not re.search(r"\bak\b", soul), "soul.md still refers to the old name"
    assert "baymax" not in soul, "soul.md still refers to the old name"


def test_soul_does_not_instruct_her_to_use_a_wrong_nickname():
    """The learner had written `- use "freddy" as nickname` into soul.md's
    learned-behaviour section, which is exactly why she answered "what's your
    name?" with "my name is freddy"."""
    soul = (ROOT / "persona" / "soul.md").read_text(encoding="utf-8").lower()
    assert "freddy" not in soul.split("## learned behaviour")[-1], (
        "a learned rule is still telling her to call herself something else"
    )


def test_system_prompt_does_not_name_the_old_assistant(cfg):
    prompt = cfg.llm.system_prompt.lower()
    assert not re.search(r"\bak\b", prompt)
    assert "friday" in prompt
    assert "baymax" not in prompt


def test_baymax_class_is_importable_with_back_compat_aliases():
    from friday.assistant import AK, BAYMAX, Baymax, Friday

    assert Baymax is BAYMAX is AK is Friday


# ── Path consistency ───────────────────────────────────────────────────────

def test_notes_dir_key_matches_what_the_code_reads(cfg):
    """The config key and the reader must agree, or saves go somewhere else."""
    configured = getattr(cfg.tools, "notes_dir", None)
    assert configured, "config.yaml no longer defines tools.notes_dir"

    tools_src = (ROOT / "backend" / "friday" / "tools.py").read_text(encoding="utf-8")
    assert 'getattr(tools_cfg, "notes_dir"' in tools_src

    resolved = Path(configured)
    if not resolved.is_absolute():
        resolved = (ROOT / "backend" / configured).resolve()
    assert resolved.exists(), f"configured notes_dir does not exist: {resolved}"


def test_memory_notes_subfolder_exists(cfg):
    vault = Path(cfg.memory.obsidian_vault)
    if not vault.is_absolute():
        vault = (ROOT / "backend" / cfg.memory.obsidian_vault).resolve()
    target = vault / cfg.memory.notes_subfolder
    assert target.exists(), (
        f"memory.notes_subfolder points at {target}, which does not exist — "
        "her existing memories would be orphaned"
    )


def test_ready_file_paths_agree():
    """run_backend.sh polls for the file server.py actually writes."""
    server = (ROOT / "backend" / "server.py").read_text(encoding="utf-8")
    launcher = (ROOT / "run_backend.sh").read_text(encoding="utf-8")
    starter = (ROOT / "start-friday.sh").read_text(encoding="utf-8")

    written = re.search(r'READY_FILE\s*=.*?/\s*"([a-z_]+)"', server)
    assert written, "could not find READY_FILE in server.py"
    name = written.group(1)

    for script_name, body in (("run_backend.sh", launcher), ("start-friday.sh", starter)):
        polled = re.search(r'READY_FILE="\$\{TMPDIR:-/tmp\}/([a-z_]+)"', body)
        assert polled, f"could not find READY_FILE in {script_name}"
        assert polled.group(1) == name, (
            f"{script_name} polls /tmp/{polled.group(1)} but server.py writes /tmp/{name}"
        )


def test_phone_token_is_not_hardcoded_in_committed_config(cfg):
    """config.yaml is committed, so it must never carry the shared secret."""
    assert not (cfg.phone.token or "").strip(), (
        "backend/config.yaml hardcodes phone.token — it belongs in .env "
        "as PHONE_HUB_TOKEN"
    )
