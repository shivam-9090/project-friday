"""P1.4.4 — saying "mhm" back, hardly ever.

Acceptance criterion from plan.exucation.md:

    never fires more than once per N seconds; never enters conversation
    history as a turn.

§11 asks for backchannels and warns about them in the same breath:

    Do not make FRIDAY say "yeah" every six seconds. That would technically
    feel human, specifically the annoying kind.

DECISION-7 settles the default: OFF. Shipped so it can be evaluated with real
use rather than argued about. So most of these tests are about the manager
declining to speak — every rule in it removes an opportunity rather than
creating one, and the tests are written to hold that shape.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from friday_core.realtime.backchannel_manager import (  # noqa: E402
    DEFAULT_PHRASES, BackchannelDecision, BackchannelManager, from_config)


def _manager(**kw) -> BackchannelManager:
    kw.setdefault("enabled", True)
    return BackchannelManager(**kw)


def _ready(**kw):
    """Conditions under which a backchannel IS allowed, so each test can spoil
    exactly one of them."""
    base = dict(utterance_id="u1", speech_seconds=10.0, pause_seconds=0.4,
                she_is_speaking=False)
    base.update(kw)
    return base


# ── off by default (DECISION-7) ─────────────────────────────────────────────

def test_it_is_off_unless_someone_turned_it_on():
    """A truthy default would ship the annoying kind of human by accident."""
    assert BackchannelManager().enabled is False


def test_a_disabled_manager_never_speaks():
    manager = BackchannelManager()

    decision = manager.consider(**_ready())

    assert decision.speak is False
    assert decision.reason == "disabled"


def test_the_shipped_config_leaves_it_off():
    from friday import config

    cfg = config.load(str(ROOT / "backend" / "config.yaml"))

    assert from_config(cfg).enabled is False


def test_a_config_with_no_section_at_all_leaves_it_off():
    from types import SimpleNamespace

    assert from_config(SimpleNamespace()).enabled is False


# ── the rate limit (the acceptance criterion) ───────────────────────────────

def test_it_never_fires_more_than_once_per_interval():
    manager = _manager(min_interval=8.0, max_per_utterance=99)
    now = 1000.0

    said = [t for t in range(0, 30)
            if manager.consider(**_ready(), now=now + t).speak]

    # one at t=0, then not again until t>=8
    assert all(b - a >= 8 for a, b in zip(said, said[1:])), said


def test_a_second_backchannel_inside_the_interval_is_refused():
    manager = _manager(min_interval=8.0)
    now = 1000.0
    assert manager.consider(**_ready(), now=now).speak is True

    decision = manager.consider(**_ready(), now=now + 3.0)

    assert decision.speak is False
    assert "since the last one" in decision.reason


def test_a_long_monologue_does_not_earn_a_grunt_every_interval():
    """The per-utterance cap. Five minutes of talking is not thirty-seven
    opportunities to say "right"."""
    manager = _manager(min_interval=8.0, max_per_utterance=2)
    now = 1000.0

    spoken = [t for t in range(0, 300, 10)
              if manager.consider(**_ready(), now=now + t).speak]

    assert len(spoken) == 2


def test_a_new_utterance_resets_the_per_utterance_cap():
    manager = _manager(min_interval=0.0, max_per_utterance=1)
    now = 1000.0
    manager.consider(**_ready(utterance_id="u1"), now=now)

    decision = manager.consider(**_ready(utterance_id="u2"), now=now + 1)

    assert decision.speak is True


def test_the_rate_limit_survives_a_new_utterance():
    """Otherwise "one per utterance" becomes "one per sentence"."""
    manager = _manager(min_interval=8.0)
    now = 1000.0
    manager.consider(**_ready(utterance_id="u1"), now=now)

    decision = manager.consider(**_ready(utterance_id="u2"), now=now + 2)

    assert decision.speak is False


# ── every other reason to stay quiet ────────────────────────────────────────

def test_it_says_nothing_while_she_is_speaking():
    """Full duplex does not mean talking to yourself."""
    decision = _manager().consider(**_ready(she_is_speaking=True))

    assert decision.speak is False
    assert "already speaking" in decision.reason


def test_it_says_nothing_in_the_first_few_seconds():
    """A backchannel one second in is not listening, it is interrupting."""
    decision = _manager(min_speech_seconds=6.0).consider(
        **_ready(speech_seconds=1.5))

    assert decision.speak is False
    assert "1.5s in" in decision.reason


def test_it_says_nothing_over_the_top_of_them():
    """Speaking over the user is what §9 spends its whole section
    preventing."""
    decision = _manager().consider(**_ready(pause_seconds=0.0))

    assert decision.speak is False
    assert "still talking" in decision.reason


def test_a_long_pause_gets_an_answer_not_a_grunt():
    """That is the end of the turn. Saying "mhm" into it is the single most
    annoying possible behaviour."""
    decision = _manager(max_pause_seconds=1.0).consider(
        **_ready(pause_seconds=2.5))

    assert decision.speak is False
    assert "end of the turn" in decision.reason


def test_every_refusal_says_why():
    """"It didn't say anything" is unanswerable without one."""
    manager = _manager()

    for kw in (dict(she_is_speaking=True), dict(speech_seconds=0.5),
               dict(pause_seconds=0.0), dict(pause_seconds=9.0)):
        assert manager.consider(**_ready(**kw)).reason


# ── what it says ────────────────────────────────────────────────────────────

def test_it_never_repeats_itself_twice_running():
    """"right. right. right." is worse than silence."""
    manager = _manager(min_interval=0.0, max_per_utterance=99)
    now = 1000.0

    said = [manager.consider(**_ready(), now=now + i).phrase for i in range(20)]

    assert all(a != b for a, b in zip(said, said[1:])), said


def test_it_only_says_things_from_the_safe_set():
    manager = _manager(min_interval=0.0, max_per_utterance=99)

    for i in range(30):
        phrase = manager.consider(**_ready(), now=1000.0 + i).phrase
        assert phrase in DEFAULT_PHRASES


def test_the_safe_set_asserts_nothing():
    """"got it" claims an understanding she has not demonstrated. The set is
    deliberately free of anything that could be read as an answer."""
    for phrase in DEFAULT_PHRASES:
        assert len(phrase.split()) <= 2
        assert phrase not in {"got it", "i see", "makes sense", "exactly"}


def test_a_single_phrase_set_still_works():
    manager = _manager(min_interval=0.0, max_per_utterance=99,
                       phrases=("mhm",))

    assert manager.consider(**_ready()).phrase == "mhm"


# ── a backchannel is not a turn (§11) ───────────────────────────────────────

def test_the_manager_can_only_return_a_phrase():
    """It has no access to history by construction: §11 says BACKCHANNEL is
    not an interrupt, not a response and not a memory turn, and the reason
    that needs stating is that every existing path here would treat it as
    one."""
    decision = _manager().consider(**_ready())

    assert isinstance(decision, BackchannelDecision)
    assert set(vars(decision)) == {"phrase", "reason"}


def test_the_module_cannot_reach_conversation_history():
    """Checked against the parsed code rather than the text, so the prose
    explaining WHY it must not touch history does not itself trip the test."""
    import ast

    source = (ROOT / "friday_core" / "realtime"
              / "backchannel_manager.py").read_text()
    names = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(a.name.split(".")[0] for a in node.names)

    for forbidden in ("messages", "history", "_last_reply", "TurnOutput",
                      "remember", "brain", "tts", "friday_core"):
        assert forbidden not in names, f"the manager can reach {forbidden}"


# ── bookkeeping ─────────────────────────────────────────────────────────────

def test_it_counts_what_it_did_and_did_not_say():
    """Annoyance is measurable, and "evaluate with real use" needs a number."""
    manager = _manager(min_interval=8.0)
    now = 1000.0
    manager.consider(**_ready(), now=now)
    manager.consider(**_ready(), now=now + 1)

    stats = manager.stats()

    assert stats["fired"] == 1
    assert stats["suppressed"] == 1
    assert stats["enabled"] is True


def test_resetting_clears_the_rate_limit():
    manager = _manager(min_interval=8.0)
    now = 1000.0
    manager.consider(**_ready(), now=now)

    manager.reset()

    assert manager.consider(**_ready(), now=now + 1).speak is True


# ── config ──────────────────────────────────────────────────────────────────

def test_config_drives_the_limits():
    from unittest.mock import MagicMock

    cfg = MagicMock()
    cfg.audio.backchannel.speak.enabled = True
    cfg.audio.backchannel.speak.min_interval_seconds = 20.0
    cfg.audio.backchannel.speak.max_per_utterance = 1
    cfg.audio.backchannel.speak.phrases = ["mhm", "sure"]

    manager = from_config(cfg)

    assert manager.enabled is True
    assert manager.min_interval == 20.0
    assert manager.max_per_utterance == 1
    assert manager.phrases == ("mhm", "sure")


def test_a_bad_config_value_falls_back():
    from unittest.mock import MagicMock

    cfg = MagicMock()
    cfg.audio.backchannel.speak.enabled = True
    cfg.audio.backchannel.speak.min_interval_seconds = "nonsense"

    assert from_config(cfg).min_interval == 8.0


def test_an_empty_phrase_list_falls_back_to_the_safe_set():
    from unittest.mock import MagicMock

    cfg = MagicMock()
    cfg.audio.backchannel.speak.enabled = True
    cfg.audio.backchannel.speak.phrases = []

    assert from_config(cfg).phrases == DEFAULT_PHRASES


# ── the wiring ──────────────────────────────────────────────────────────────

ASSISTANT_SRC = (ROOT / "backend" / "friday" / "assistant.py").read_text()


def test_a_backchannel_never_goes_through_the_speak_path():
    """`_speak` records her last reply — which the echo filter compares
    against — emits a speaking state, and would make a grunt look like an
    answer. §11: not an interrupt, not a response, not a memory turn."""
    body = ASSISTANT_SRC[ASSISTANT_SRC.index("def _maybe_backchannel"):]
    body = body[:body.index("\n    def ", 10)]

    assert "self._speak(" not in body
    assert "self.tts.say(" in body


def test_it_is_told_whether_she_is_already_speaking():
    body = ASSISTANT_SRC[ASSISTANT_SRC.index("def _maybe_backchannel"):]
    body = body[:body.index("\n    def ", 10)]

    assert "she_is_speaking=" in body
    assert "gate.is_speaking()" in body


def test_the_utterance_scopes_the_per_utterance_cap():
    """The draft turn's id is exactly "this thing the user is currently
    saying" (P1.3.1)."""
    body = ASSISTANT_SRC[ASSISTANT_SRC.index("def _maybe_backchannel"):]
    body = body[:body.index("\n    def ", 10)]

    assert 'utterance_id=getattr(draft, "id", "")' in body


def test_a_failing_tts_does_not_break_capture():
    """A listening noise is the least important thing in the system."""
    body = ASSISTANT_SRC[ASSISTANT_SRC.index("def _maybe_backchannel"):]
    body = body[:body.index("\n    def ", 10)]

    assert "except Exception" in body


def test_a_disabled_manager_costs_nothing_per_frame():
    """This runs every 32ms during capture."""
    body = ASSISTANT_SRC[ASSISTANT_SRC.index("def _maybe_backchannel"):]
    body = body[:body.index("\n    def ", 10)]

    assert "not manager.enabled" in body
    assert body.index("not manager.enabled") < body.index("manager.consider")


def test_the_stub_assistant_tolerates_it():
    from unittest.mock import MagicMock

    from friday.assistant import Baymax

    stub = object.__new__(Baymax)

    stub._maybe_backchannel(MagicMock())          # must not raise


def test_a_disabled_manager_says_nothing_through_the_assistant():
    from unittest.mock import MagicMock

    from friday.assistant import Baymax

    stub = object.__new__(Baymax)
    stub._backchannels = BackchannelManager()     # off
    stub.tts = MagicMock()

    stub._maybe_backchannel(MagicMock(id="u1", age_seconds=30.0, stable_for=0.4))

    stub.tts.say.assert_not_called()


def test_an_enabled_manager_speaks_through_the_assistant():
    from unittest.mock import MagicMock

    from friday.assistant import Baymax

    stub = object.__new__(Baymax)
    stub._backchannels = _manager(min_interval=0.0)
    stub._source_gate = None
    stub.tts = MagicMock()

    stub._maybe_backchannel(MagicMock(id="u1", age_seconds=30.0, stable_for=0.4))

    stub.tts.say.assert_called_once()
    assert stub.tts.say.call_args[0][0] in DEFAULT_PHRASES
