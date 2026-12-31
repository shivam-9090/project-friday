"""P3.1.2 — one body, several devices, not several integrations.

Acceptance criterion from plan.exucation.md:

    unplugging earbuds changes `speech.provider` without any conceptual
    "system change"; the trace shows a body reconfiguration event, not a
    session restart.

`4th-talk.md` §2:

    We have been thinking: phone, PC, earbuds, server, camera — as separate
    integrations. Instead FRIDAY should think of them as its current body.

    Now you can walk away from the PC and FRIDAY doesn't conceptually change
    systems. Its **body configuration changed**.

The criterion is a statement about how the code is SHAPED, not about what it
does. Both designs produce sound from a different speaker. The difference is
whether the system understood that as "the same body, a different organ" or as
"a new session on a new device" — and the second takes the conversation, the
priorities and the open loops with it every time you take your headphones off.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from friday_core.life.body import (  # noqa: E402
    DEGRADED_BELOW, BodyState, Faculty, Health, Organ, Reconfiguration)


def _office_body() -> BodyState:
    body = BodyState()
    body.attach(Faculty.HEARING, "desktop-mic", quality=0.9)
    body.attach(Faculty.SPEECH, "desktop-speakers", quality=0.85)
    body.attach(Faculty.SPEECH, "bluetooth-earbuds", quality=0.95)
    body.attach(Faculty.VISION, "office-monitor")
    body.attach(Faculty.HANDS, "office-pc")
    return body


# ── the acceptance criterion ────────────────────────────────────────────────

def test_unplugging_earbuds_changes_the_speech_provider():
    body = _office_body()
    assert body.state(Faculty.SPEECH).provider == "bluetooth-earbuds"

    body.detach(Faculty.SPEECH, "bluetooth-earbuds", reason="disconnected")

    assert body.state(Faculty.SPEECH).provider == "desktop-speakers"


def test_it_is_recorded_as_a_body_reconfiguration():
    """A reconfiguration that was only a log line would be indistinguishable
    from the session restart it is meant not to be."""
    body = _office_body()

    change = body.detach(Faculty.SPEECH, "bluetooth-earbuds")

    assert isinstance(change, Reconfiguration)
    assert change.as_dict()["event"] == "body_reconfiguration"
    assert str(change) == "speech: bluetooth-earbuds -> desktop-speakers"


def test_nothing_else_about_her_changes():
    """No conceptual "system change". Hearing, vision and hands are untouched
    because they were never involved."""
    body = _office_body()
    before = {f: body.state(f).provider for f in Faculty}

    body.detach(Faculty.SPEECH, "bluetooth-earbuds")

    after = {f: body.state(f).provider for f in Faculty}
    assert {f for f in Faculty if before[f] != after[f]} == {Faculty.SPEECH}


def test_the_body_module_cannot_touch_the_conversation():
    """The failure mode being designed against: a device change that takes the
    session with it."""
    source = (ROOT / "friday_core" / "life" / "body.py").read_text()
    names = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)

    for forbidden in ("ConversationSession", "conversation_id", "reset",
                      "restart", "messages"):
        assert forbidden not in names


# ── a faculty always exists ─────────────────────────────────────────────────

def test_losing_every_provider_impairs_a_faculty_rather_than_removing_it():
    """She still HAS speech when the speakers are unplugged; she cannot
    currently speak. "No speech faculty" invites code that skips the concept;
    "speech is impaired" is a state something can act on."""
    body = _office_body()

    body.detach(Faculty.SPEECH, "bluetooth-earbuds")
    body.detach(Faculty.SPEECH, "desktop-speakers")

    assert Faculty.SPEECH in body.impaired()
    assert body.state(Faculty.SPEECH).health is Health.IMPAIRED
    assert body.state(Faculty.SPEECH).provider == ""


def test_every_faculty_exists_from_the_start():
    body = BodyState()

    assert set(body.faculties) == set(Faculty)
    assert body.impaired() == list(Faculty)


def test_the_faculties_are_the_ones_in_section_two():
    assert {f.value for f in Faculty} == {"hearing", "speech", "vision",
                                          "hands", "position"}


def test_a_faculty_cannot_be_invented_at_runtime():
    """Same rule as the drive set: a faculty that can be added at runtime is a
    body part something else decided she has."""
    Faculty.TELEPATHY = "telepathy"
    try:
        assert "telepathy" not in {f.value for f in Faculty}
        with pytest.raises(ValueError):
            Faculty("telepathy")
    finally:
        del Faculty.TELEPATHY


# ── quality is not availability ─────────────────────────────────────────────

def test_a_bad_microphone_is_degraded_not_absent():
    """Earbuds at 0.4 and a desktop microphone at 0.9 are both available; one
    of them is why she keeps mishearing you."""
    body = BodyState()
    body.attach(Faculty.HEARING, "cheap-headset", quality=0.3)

    assert body.state(Faculty.HEARING).health is Health.DEGRADED
    assert Faculty.HEARING in body.degraded()
    assert body.state(Faculty.HEARING).provider == "cheap-headset"


def test_the_best_organ_serves_the_faculty():
    body = BodyState()
    body.attach(Faculty.HEARING, "desktop-mic", quality=0.7)
    body.attach(Faculty.HEARING, "moto-g54", quality=0.95)

    assert body.state(Faculty.HEARING).provider == "moto-g54"


def test_a_device_you_just_plugged_in_wins_a_tie():
    """A device you just attached is a device you meant to use."""
    body = BodyState()
    body.attach(Faculty.SPEECH, "speakers", quality=0.9)
    body.attach(Faculty.SPEECH, "earbuds", quality=0.9)

    assert body.state(Faculty.SPEECH).provider == "earbuds"


def test_quality_can_change_without_the_device_leaving():
    body = BodyState()
    body.attach(Faculty.HEARING, "desktop-mic", quality=0.9)
    body.attach(Faculty.HEARING, "moto-g54", quality=0.95)

    change = body.set_quality(Faculty.HEARING, "moto-g54", 0.2)

    assert body.state(Faculty.HEARING).provider == "desktop-mic"
    assert change is not None


def test_the_degraded_threshold_is_stated_once():
    assert 0 < DEGRADED_BELOW < 1


# ── organs are not faculties ────────────────────────────────────────────────

def test_organs_are_tracked_separately():
    """Nobody perceives with Postgres. They are what must be alive for the
    faculties to work, which is why they are watched separately."""
    body = BodyState()
    body.set_organ(Organ.REASONING, Health.AVAILABLE)
    body.set_organ(Organ.CACHE, Health.IMPAIRED)

    assert body.failing_organs() == [Organ.CACHE]


def test_the_organs_are_the_ones_in_section_two():
    assert {o.value for o in Organ} >= {"postgres", "redis", "ollama", "stt",
                                        "tts", "workers"}


def test_a_failing_organ_shows_in_the_description():
    body = _office_body()
    body.set_organ(Organ.CACHE, Health.IMPAIRED)

    assert "organs down: redis" in body.describe()


# ── history ─────────────────────────────────────────────────────────────────

def test_attaching_something_new_is_a_reconfiguration():
    body = BodyState()

    change = body.attach(Faculty.SPEECH, "earbuds")

    assert change.gained is True
    assert str(change) == "speech: now using earbuds"


def test_losing_the_last_provider_is_a_reconfiguration():
    body = BodyState()
    body.attach(Faculty.SPEECH, "earbuds")

    change = body.detach(Faculty.SPEECH, "earbuds")

    assert change.lost is True
    assert str(change) == "speech: lost earbuds"


def test_a_change_that_changes_nothing_is_not_recorded():
    """Detaching a spare organ that was not serving the faculty is not a body
    reconfiguration, and recording it would bury the ones that are."""
    body = _office_body()

    change = body.detach(Faculty.SPEECH, "desktop-speakers")

    assert change is None
    assert body.state(Faculty.SPEECH).provider == "bluetooth-earbuds"


def test_detaching_something_absent_is_not_an_error():
    assert BodyState().detach(Faculty.SPEECH, "never-attached") is None


def test_attaching_the_same_device_twice_does_not_duplicate_it():
    body = BodyState()
    body.attach(Faculty.HEARING, "desktop-mic", quality=0.5)
    body.attach(Faculty.HEARING, "desktop-mic", quality=0.9)

    assert len(body.state(Faculty.HEARING).providers) == 1
    assert body.state(Faculty.HEARING).quality == 0.9


def test_when_the_microphone_changed_is_answerable():
    body = _office_body()
    body.detach(Faculty.SPEECH, "bluetooth-earbuds")

    assert body.history[-1].faculty is Faculty.SPEECH
    assert body.history[-1].at > 0


def test_the_history_is_bounded():
    body = BodyState()
    body.max_history = 5
    for i in range(50):
        body.attach(Faculty.HANDS, f"device-{i}")

    assert len(body.history) == 5


# ── the whole body ──────────────────────────────────────────────────────────

def test_she_can_describe_her_own_body():
    description = _office_body().describe()

    assert "hearing through desktop-mic" in description
    assert "speech through bluetooth-earbuds" in description
    assert "no position" in description


def test_the_devices_are_listable_across_faculties():
    body = _office_body()

    assert set(body.devices()) == {"desktop-mic", "desktop-speakers",
                                   "bluetooth-earbuds", "office-monitor",
                                   "office-pc"}


def test_the_body_serialises():
    payload = _office_body().as_dict()

    assert payload["faculties"]["speech"]["provider"] == "bluetooth-earbuds"
    assert "position" in payload["impaired"]
    assert payload["summary"]
