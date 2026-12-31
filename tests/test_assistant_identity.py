"""She must not introduce herself by her old name.

The rename baymax -> friday changed the wake word, the config and the persona
files on disk — but left twelve system prompts telling the model "you are
BAYMAX", including the ones behind vision, reflection, learning, the chief-of-
staff briefs and the NightOps planner. Every one of those reached the model
live, so she would answer to, and call herself, a name the project no longer
uses. That is precisely the class of bug this project keeps hitting: two
implementations of the same fact, drifting, with the wrong one live.

The class `Baymax` deliberately keeps its name (imports and ~1200 tests depend
on it), as do the logger and log file. Those are identifiers. This guards the
strings the MODEL reads and the USER hears.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
PACKAGE = ROOT / "backend" / "friday"

#: Identifiers, not identity. Renaming these breaks imports or orphans logs.
_ALLOWED = re.compile(
    r"class Baymax\b|Baymax\.__init__|\bBaymax\(|=\s*Baymax\b|import .*\bBaymax\b|"
    r"getLogger\(\"baymax|\"baymax\.log\"|logs / \"baymax|baymax\.hallucinations|"
    r"_SELF_REPO_ALIASES|Back-compat aliases|^BAYMAX = |^AK = ")


def _offending_lines(path: Path) -> list[str]:
    return [f"{path.name}:{n}: {line.strip()}"
            for n, line in enumerate(path.read_text().splitlines(), 1)
            if "baymax" in line.lower() and not _ALLOWED.search(line)]


@pytest.mark.parametrize("path", sorted(PACKAGE.glob("*.py")), ids=lambda p: p.name)
def test_no_module_still_calls_her_by_her_old_name(path):
    offenders = _offending_lines(path)
    assert offenders == [], "stale identity:\n" + "\n".join(offenders)


def test_no_system_prompt_tells_the_model_it_is_baymax():
    """The specific failure: `"you are BAYMAX, boss's personal assistant"`."""
    for path in PACKAGE.glob("*.py"):
        text = path.read_text().lower()
        assert "you are baymax" not in text, f"{path.name} still asserts the old identity"


def test_the_config_agrees_with_the_prompts():
    cfg = yaml.safe_load((ROOT / "backend" / "config.yaml").read_text())

    assert cfg["assistant_name"].lower() == "friday"
    assert cfg["wake_word"].lower() == "friday"
    # "freddy" is what whisper actually produced, repeatedly. An alias list
    # that does not contain the real mishearing is decorative.
    assert "freddy" in [a.lower() for a in cfg["wake_aliases"]]


def test_the_wake_word_is_in_the_stt_bias_vocabulary():
    """Whisper transcribed the wake word as "freddy" until it was biased. A
    wake word the recognizer has never been told about is the reported bug."""
    from friday import stt  # noqa: E402

    source = Path(stt.__file__).read_text().lower()
    assert '"friday"' in source


def test_the_notes_file_is_not_named_after_the_old_assistant():
    cfg = yaml.safe_load((ROOT / "backend" / "config.yaml").read_text())

    assert "baymax" not in cfg["tools"]["notes_file"]
    assert "baymax" not in cfg["tools"]["notes_dir"]
