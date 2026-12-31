"""P3.2.2 — maintaining operating conditions without being told to.

Acceptance criterion from plan.exucation.md:

    an induced STT latency regression is detected as a deviation and produces
    a candidate corrective action — *without* notifying the user (most
    deviations end in quiet correction).

    **Critical constraint:** drives are designed by you and are not
    model-extensible. The LLM cannot invent a new drive. This must be
    structurally enforced, not merely intended.

The interesting half is "without notifying the user". A system that reports
every deviation is a monitoring dashboard with a voice, and it is worse than
silence: what is wanted is for the latency to go back to normal, not to be
informed that it did not. §3's own worked example ends in "inspect metrics ->
identify GPU contention -> pause workload -> remeasure -> recover", with no
line where the user appears.

The constraint is the other half, and §3 says why in one sentence: "The LLM
cannot invent a new drive like 'acquire more GPUs' and begin a financial
adventure."
"""
from __future__ import annotations

import ast
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from friday_core.life.drives import (  # noqa: E402
    DESIRED, WATCHES, Correction, Deviation, Drive, Homeostasis, Severity,
    evaluate)
from friday_core.life.interoception import BodyReport, Reading, State  # noqa: E402

SOURCE = (ROOT / "friday_core" / "life" / "drives.py").read_text()


def _reading(name, value, state, detail="", unit="ms"):
    return Reading(name, value, unit, state, detail, "spans")


def _body(*readings):
    return BodyReport(readings=list(readings))


# ── the acceptance scenario ─────────────────────────────────────────────────

def test_an_stt_regression_is_detected_as_a_deviation():
    """§3's own example: desired STT healthy, observed p95 = 2.8 seconds."""
    deviations = evaluate(_body(
        _reading("stt.latency", 2800.0, State.CRITICAL, "median of 12"),
        _reading("cpu", 12.0, State.HEALTHY, "", "%")))

    assert len(deviations) == 1
    assert deviations[0].drive is Drive.AVAILABILITY
    assert "stt.latency" in deviations[0].observed


def test_it_produces_a_candidate_corrective_action():
    deviation = evaluate(_body(
        _reading("stt.latency", 2800.0, State.CRITICAL)))[0]

    assert deviation.corrections
    assert any("resident in vram" in c.action for c in deviation.corrections)


def test_it_does_not_notify_the_user():
    """The clause that matters. Most deviations end in quiet correction."""
    deviations = evaluate(_body(_reading("stt.latency", 2800.0, State.CRITICAL)))

    assert deviations[0].should_tell_the_user is False
    assert Homeostasis().to_escalate(deviations) == []


def test_the_deviation_says_what_was_expected_as_well_as_what_happened():
    """"STT is slow" is half a report. "Wanted stt/llm/tts within budget, saw
    2800ms" is the whole one."""
    deviation = evaluate(_body(_reading("stt.latency", 2800.0, State.CRITICAL)))[0]

    assert deviation.desired == DESIRED[Drive.AVAILABILITY]
    assert deviation.observed


# ── the user is told only when there is nothing to try ──────────────────────

def test_a_breach_with_nothing_to_try_reaches_the_user():
    deviation = Deviation(drive=Drive.SECURITY, severity=Severity.BREACH,
                          desired="within policy", observed="policy violated",
                          corrections=[])

    assert deviation.should_tell_the_user is True


def test_a_breach_with_something_to_try_does_not():
    """Trying first is the whole idea. Reporting a problem FRIDAY could have
    fixed is asking the user to do her job."""
    deviation = Deviation(drive=Drive.RESOURCE_SAFETY, severity=Severity.BREACH,
                          desired="within bounds", observed="gpu full",
                          corrections=[Correction("unload idle models", "frees vram")])

    assert deviation.should_tell_the_user is False


def test_drift_never_reaches_the_user():
    """Outside preferred bounds but still working is not worth a
    conversation."""
    deviation = Deviation(drive=Drive.RESOURCE_SAFETY, severity=Severity.DRIFT,
                          desired="within bounds", observed="gpu at 85%",
                          corrections=[])

    assert deviation.should_tell_the_user is False


def test_critical_is_a_breach_and_pressure_is_drift():
    breach = evaluate(_body(_reading("gpu.memory", 96.0, State.CRITICAL, "", "%")))
    drift = evaluate(_body(_reading("gpu.memory", 85.0, State.PRESSURED, "", "%")))

    assert breach[0].severity is Severity.BREACH
    assert drift[0].severity is Severity.DRIFT


# ── the drive set is fixed, structurally ────────────────────────────────────

def test_the_drives_are_exactly_the_eight_in_section_three():
    assert {d.value for d in Drive} == {
        "security", "integrity", "availability", "resource_safety",
        "connectivity", "continuity", "privacy", "knowledge_quality"}


def test_there_is_no_way_to_add_a_drive_at_runtime():
    """"Structurally enforced, not merely intended." A drive that can be added
    at runtime is a drive that can be added by something that read a web
    page."""
    functions = {n.name for n in ast.walk(ast.parse(SOURCE))
                 if isinstance(n, ast.FunctionDef)}

    for forbidden in ("register_drive", "add_drive", "register", "extend"):
        assert forbidden not in functions


def test_a_drive_cannot_be_invented_at_runtime():
    """An Enum's MEMBERS are fixed at class-creation time. Setting a stray
    class attribute is possible in Python and is not the same thing — it does
    not become a drive, so nothing that iterates the drives or looks one up by
    value can ever see it, which is the property that matters."""
    Drive.ACQUIRE_MORE_GPUS = "acquire_more_gpus"     # allowed, and inert
    try:
        assert "acquire_more_gpus" not in {d.value for d in Drive}
        with pytest.raises(ValueError):
            Drive("acquire_more_gpus")
        assert Drive.ACQUIRE_MORE_GPUS not in list(Drive)
    finally:
        del Drive.ACQUIRE_MORE_GPUS


def test_every_drive_has_a_stated_desired_condition():
    """A drive with no desired state cannot deviate, which would make it
    decorative."""
    for drive in Drive:
        assert DESIRED.get(drive)


def test_the_corrections_are_a_fixed_table_too():
    """The point of a fixed drive set is that the corrections are fixed as
    well. A system that could invent them would have invented a drive in all
    but name.

    Checked structurally rather than by searching the source for words — the
    first version scanned for "acquire" and tripped on the docstring
    explaining why it must not appear, which is the same trap the backchannel
    manager's history test fell into."""
    functions = {n.name for n in ast.walk(ast.parse(SOURCE))
                 if isinstance(n, ast.FunctionDef)}

    assert "_corrections_for" in functions
    for forbidden in ("register_correction", "add_correction",
                      "propose_correction", "learn_correction"):
        assert forbidden not in functions


def test_an_unrecognised_reading_gets_no_correction_rather_than_a_guess():
    """Inventing a plausible-sounding fix for something the table does not
    cover is how "acquire more GPUs" gets proposed."""
    from friday_core.life.drives import _corrections_for

    assert _corrections_for(_reading("something.new", 99.0, State.CRITICAL)) == []


# ── nothing here acts ───────────────────────────────────────────────────────

def test_the_module_cannot_execute_anything():
    """A deviation produces a CANDIDATE. The kernel decides whether it runs —
    L3, and a drive system that acted directly would be a second policy path
    around the first."""
    names = set()
    for node in ast.walk(ast.parse(SOURCE)):
        if isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(a.name.split(".")[0] for a in node.names)

    for forbidden in ("subprocess", "os", "call", "run", "execute", "kill",
                      "Popen", "system"):
        assert forbidden not in names


def test_a_correction_carries_the_kernels_own_risk_vocabulary():
    """Reused so a correction is authorised by exactly the machinery every
    other action is."""
    deviation = evaluate(_body(_reading("gpu.memory", 96.0, State.CRITICAL, "", "%")))[0]

    assert all(c.risk in ("R0", "R1", "R2", "R3") for c in deviation.corrections)


def test_a_correction_says_why():
    """A proposal a person cannot evaluate is a proposal they will approve
    without reading."""
    for deviation in evaluate(_body(
            _reading("gpu.memory", 96.0, State.CRITICAL, "held by python", "%"))):
        assert all(c.why for c in deviation.corrections)


def test_corrections_are_local_and_reversible_by_default():
    deviation = evaluate(_body(_reading("stt.latency", 2800.0, State.CRITICAL)))[0]

    assert all(c.reversible for c in deviation.corrections)


# ── healthy and unknown produce nothing ─────────────────────────────────────

def test_a_healthy_body_deviates_from_nothing():
    assert evaluate(_body(_reading("cpu", 12.0, State.HEALTHY, "", "%"),
                          _reading("stt.latency", 400.0, State.HEALTHY))) == []


def test_an_unreadable_sense_is_not_a_deviation():
    """A probe that could not run is a gap in perception, not a fault — the
    same rule interoception applies, and applying it differently here would
    make every machine without a GPU permanently deviant."""
    assert evaluate(_body(Reading("gpu.memory", detail="no nvidia-smi"))) == []


def test_an_empty_body_produces_nothing():
    assert evaluate(BodyReport()) == []


# ── knowledge quality: the drive whose body is the mind ─────────────────────

class _Contradictions:
    def __init__(self, summaries):
        self._summaries = summaries

    def open_contradictions(self):
        return [type("C", (), {"summary": s})() for s in self._summaries]


class _Belief:
    def __init__(self, claim, stale):
        self.claim = claim
        self._stale = stale

    def is_stale(self):
        return self._stale


def test_unresolved_contradictions_are_a_deviation():
    """§3 lists knowledge quality alongside thermals because a mind full of
    contradicted claims is as broken as a hot GPU."""
    deviations = evaluate(BodyReport(), contradictions=_Contradictions(
        ["health_tool says up; container_probe says down"]))

    assert deviations[0].drive is Drive.KNOWLEDGE_QUALITY
    assert "1 unresolved contradiction" in deviations[0].observed


def test_expired_beliefs_are_a_deviation():
    """Acting on an expired belief is acting on the past."""
    deviations = evaluate(BodyReport(), beliefs=[_Belief("redis is up", True),
                                                _Belief("disk is fine", False)])

    assert "1 belief(s) past their expiry" in deviations[0].observed


def test_a_healthy_mind_deviates_from_nothing():
    assert evaluate(BodyReport(), beliefs=[_Belief("x", False)],
                    contradictions=_Contradictions([])) == []


def test_a_broken_epistemic_layer_does_not_break_the_check():
    """Homeostasis runs continuously. It must not be the thing that falls
    over."""
    class Exploding:
        def open_contradictions(self):
            raise RuntimeError("redis is gone")

    assert evaluate(BodyReport(), contradictions=Exploding()) == []


# ── recurrence ──────────────────────────────────────────────────────────────

def test_a_repeating_deviation_is_countable():
    """Something that deviates once is weather. Something that deviates
    fifteen times in an hour is a fault, and only the count says which."""
    homeostasis = Homeostasis()
    for _ in range(5):
        homeostasis.check(_body(_reading("stt.latency", 2800.0, State.CRITICAL)))

    assert homeostasis.recurring(Drive.AVAILABILITY) == 5
    assert homeostasis.recurring(Drive.SECURITY) == 0


def test_old_deviations_fall_out_of_the_recent_count():
    homeostasis = Homeostasis()
    homeostasis.check(_body(_reading("stt.latency", 2800.0, State.CRITICAL)))
    homeostasis.history[0].at = time.time() - 7200

    assert homeostasis.recurring(Drive.AVAILABILITY, within=3600) == 0


def test_the_history_is_bounded():
    homeostasis = Homeostasis(max_history=10)
    for _ in range(50):
        homeostasis.check(_body(_reading("stt.latency", 2800.0, State.CRITICAL)))

    assert len(homeostasis.history) == 10


def test_deviations_serialise_for_the_dashboard():
    payload = evaluate(_body(_reading("stt.latency", 2800.0, State.CRITICAL)))[0].as_dict()

    for key in ("drive", "severity", "desired", "observed", "corrections",
                "escalate"):
        assert key in payload
    assert payload["escalate"] is False


def test_stats_report_which_drives_are_deviating():
    homeostasis = Homeostasis()
    homeostasis.check(_body(_reading("stt.latency", 2800.0, State.CRITICAL),
                            _reading("gpu.memory", 96.0, State.CRITICAL, "", "%")))

    stats = homeostasis.stats()

    assert stats["by_drive"]["availability"] == 1
    assert stats["by_drive"]["resource_safety"] == 1
