"""P3.2.1 — what FRIDAY can feel about her own body.

Acceptance criterion from plan.exucation.md:

    "how are you running?" answers with real evidence, in the shape of the §4
    worked example. VRAM residency (Incident D) is one of these signals.

`4th-talk.md` §4 gives the example and then the specification in one line:

    "Everything important is healthy. GPU usage is high because NightOps is
    running, but realtime voice still has reserved capacity."

    That is much more interesting than returning `nvidia-smi`.

Anyone can print a number. What §4 asks for is the interpretation: which
numbers matter, what they mean together, and what is CAUSING the ones that
look wrong.

This module exists because of an incident. The model ran at 58% VRAM and 42%
CPU because a background job held 21.8GB, and turns went from nine seconds to
fifty. It was found by hand, after the fact, by someone who thought to look —
because nothing was watching. Every signal needed was available the whole
time, which is why `test_the_incident_this_module_exists_for` is the test that
matters most here.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from friday_core.life.interoception import (  # noqa: E402
    BodyReport, InternalSense, Reading, State, _threshold, machine, pipeline)


def _reading(name, value=50.0, state=State.HEALTHY, detail="", unit="%"):
    return Reading(name, value, unit, state, detail, "test")


# ── the incident ────────────────────────────────────────────────────────────

def test_the_incident_this_module_exists_for():
    """A background job holds the VRAM, the model is evicted, turns take fifty
    seconds. Every signal was available and nothing was watching."""
    report = BodyReport(readings=[
        _reading("gpu.memory", 96.0, State.CRITICAL,
                 "held by python (pid 15803) 21.3GB"),
        _reading("gpu.free", 1.2, State.CRITICAL,
                 "held by python (pid 15803) 21.3GB", "GB"),
        _reading("llm.latency", 50120.0, State.CRITICAL, "median of 8", "ms"),
        _reading("cpu", 42.0, State.HEALTHY),
    ])

    summary = report.describe()

    assert report.healthy is False
    assert report.worst is State.CRITICAL
    assert "gpu.memory is critical" in summary
    assert "held by python (pid 15803) 21.3GB" in summary


def test_the_answer_names_what_is_causing_it():
    """"GPU busy" is visible and useless. "22.4GB held by python" is the
    answer, and during the incident a person had to go and find it."""
    report = BodyReport(readings=[
        _reading("gpu.memory", 96.0, State.PRESSURED, "held by python 21.3GB")])

    assert "held by python" in report.describe()


# ── §4's worked example ─────────────────────────────────────────────────────

def test_a_healthy_body_says_so_plainly():
    report = BodyReport(readings=[_reading("gpu.memory", 30.0),
                                  _reading("cpu", 12.0),
                                  _reading("ram", 18.0)])

    assert report.describe() == "everything important is healthy."
    assert report.healthy is True


def test_pressure_is_reported_without_alarm():
    """§4's own example is pressure, not failure: "GPU usage is high because
    NightOps is running, but realtime voice still has reserved capacity"."""
    report = BodyReport(readings=[
        _reading("gpu.memory", 85.0, State.PRESSURED, "nightops is running"),
        _reading("cpu", 12.0)])

    summary = report.describe()

    assert summary.startswith("everything important is working")
    assert "gpu.memory is under pressure — nightops is running" in summary
    assert report.healthy is False


def test_the_summary_is_assembled_not_written_by_a_model():
    """The point of the module is that this is DERIVABLE. A sentence a model
    produced about metrics it was shown would be a guess about numbers we
    already have exactly."""
    import ast

    source = (ROOT / "friday_core" / "life" / "interoception.py").read_text()
    names = {n.attr for n in ast.walk(ast.parse(source))
             if isinstance(n, ast.Attribute)}

    for forbidden in ("respond", "simple_chat", "chat", "generate"):
        assert forbidden not in names


# ── unknown is a state, not a zero ──────────────────────────────────────────

def test_an_unreadable_sense_says_unknown_rather_than_zero():
    """A GPU probe that fails and reports 0% looks like an IDLE GPU, which is
    the most dangerous possible misreading of a saturated machine."""
    reading = Reading("gpu", detail="nvidia-smi did not answer")

    assert reading.state is State.UNKNOWN
    assert reading.value is None
    assert reading.known is False


def test_unknown_does_not_make_the_body_unhealthy():
    """A probe that could not run is a gap in PERCEPTION, not a fault in the
    body. Conflating them makes every machine without a GPU permanently ill."""
    report = BodyReport(readings=[_reading("cpu", 12.0),
                                  Reading("gpu", detail="no nvidia-smi")])

    assert report.healthy is True
    assert report.worst is State.UNKNOWN


def test_what_could_not_be_read_is_still_reported():
    """Silently omitting it would make a blind spot look like good news."""
    report = BodyReport(readings=[_reading("cpu", 12.0),
                                  Reading("gpu", detail="no nvidia-smi")])

    assert "gpu is not readable" in report.describe()


def test_several_unreadable_senses_are_listed_together():
    report = BodyReport(readings=[
        Reading("stt.latency"), Reading("llm.latency"), _reading("cpu", 5.0)])

    assert "stt.latency, llm.latency are not readable" in report.describe()


def test_a_failing_probe_does_not_stop_the_others():
    def broken():
        raise RuntimeError("sensor is gone")

    sense = InternalSense(probes=(broken, lambda: [_reading("cpu", 12.0)]))

    report = sense.read()

    assert report.by_name("cpu").state is State.HEALTHY
    assert any("probe failed" in r.detail for r in report.readings)


# ── a reading is a measurement, not a number ────────────────────────────────

def test_every_reading_carries_a_time_and_a_source():
    """A metric with no timestamp is a claim about now that might be an hour
    old."""
    report = InternalSense(probes=(lambda: [_reading("cpu", 12.0)],)).read()

    reading = report.by_name("cpu")
    assert reading.at > 0
    assert reading.source == "test"
    assert reading.age() < 5


def test_readings_serialise_for_the_dashboard():
    payload = _reading("gpu.memory", 88.0, State.PRESSURED, "held by python").as_dict()

    for key in ("name", "value", "unit", "state", "detail", "source", "at"):
        assert key in payload


def test_the_whole_report_serialises():
    payload = BodyReport(readings=[_reading("cpu", 12.0)]).as_dict()

    assert payload["state"] == "healthy"
    assert payload["healthy"] is True
    assert payload["summary"]
    assert len(payload["readings"]) == 1


# ── severity ────────────────────────────────────────────────────────────────

def test_the_worst_thing_wins():
    report = BodyReport(readings=[_reading("a", state=State.HEALTHY),
                                  _reading("b", state=State.PRESSURED),
                                  _reading("c", state=State.CRITICAL)])

    assert report.worst is State.CRITICAL


def test_critical_is_reported_before_pressure():
    """Someone reading this in an outage needs the fault first, not a list."""
    report = BodyReport(readings=[
        _reading("gpu.free", 0.5, State.CRITICAL, "", "GB"),
        _reading("cpu", 88.0, State.PRESSURED)])

    assert report.describe().startswith("gpu.free is critical")


def test_thresholds_run_the_right_way():
    assert _threshold(50, 80, 95) is State.HEALTHY
    assert _threshold(85, 80, 95) is State.PRESSURED
    assert _threshold(99, 80, 95) is State.CRITICAL


def test_an_empty_body_is_unknown_rather_than_healthy():
    """Nothing sensed is not the same as nothing wrong."""
    assert BodyReport().worst is State.UNKNOWN


# ── sensing must not become the thing it is measuring ───────────────────────

def test_readings_are_cached_briefly():
    """`nvidia-smi` on a saturated machine is not cheap, and a self-model that
    slows the system down to observe it is measuring something it caused."""
    calls = []
    sense = InternalSense(probes=(lambda: calls.append(1) or [_reading("cpu")],),
                          cache_seconds=60)

    sense.read()
    sense.read()
    sense.read()

    assert len(calls) == 1


def test_a_forced_read_bypasses_the_cache():
    calls = []
    sense = InternalSense(probes=(lambda: calls.append(1) or [_reading("cpu")],),
                          cache_seconds=60)
    sense.read()

    sense.read(force=True)

    assert len(calls) == 2


def test_probes_are_bounded_in_time():
    """A sense that hangs is worse than one that fails: interoception must
    never be the reason a turn is slow."""
    from friday_core.life.interoception import PROBE_TIMEOUT

    assert PROBE_TIMEOUT <= 2.0


# ── latency comes from spans, not from a second measurement ─────────────────

def test_stage_latency_is_derived_from_the_black_box():
    """The spans have recorded STT, LLM and TTS since Phase 0. Measuring them
    again would be a second answer to a question already answered."""
    from types import SimpleNamespace

    spans = [SimpleNamespace(name="stt.transcribe", duration_ms=900.0, failed=False),
             SimpleNamespace(name="stt.transcribe", duration_ms=1100.0, failed=False),
             SimpleNamespace(name="llm.generate", duration_ms=20000.0, failed=False)]

    readings = pipeline(spans)

    stt = next(r for r in readings if r.name == "stt.latency")
    llm = next(r for r in readings if r.name == "llm.latency")
    assert stt.state is State.HEALTHY
    assert llm.state is State.CRITICAL


def test_no_turns_yet_is_unknown_not_zero_latency():
    readings = pipeline([])

    assert all(r.state is State.UNKNOWN for r in readings)
    assert "no turns recorded yet" in readings[0].detail


def test_the_tool_failure_rate_is_sensed():
    from types import SimpleNamespace

    spans = [SimpleNamespace(name="tool.run_shell", duration_ms=10.0, failed=True),
             SimpleNamespace(name="tool.run_shell", duration_ms=10.0, failed=False)]

    rate = next(r for r in pipeline(spans) if r.name == "tool.failures")

    assert rate.value == 50.0
    assert rate.state is State.CRITICAL
    assert rate.detail == "1 of 2"


# ── against the real machine ────────────────────────────────────────────────

def test_the_machine_probe_reads_this_box():
    """CPU-only and safe to run anywhere — psutil, not the GPU."""
    readings = {r.name: r for r in machine()}

    assert readings["cpu"].known
    assert readings["ram"].known
    assert 0 <= readings["ram"].value <= 100


def test_a_full_read_produces_an_answer_on_this_machine():
    report = InternalSense().read(force=True)

    assert report.readings
    assert report.describe()
    assert report.as_dict()["state"] in {s.value for s in State}


# ── the wiring ──────────────────────────────────────────────────────────────

TOOLS_SRC = (ROOT / "backend" / "friday" / "tools.py").read_text()


def test_she_can_be_asked_how_she_is_running():
    """The literal question §4 is written around."""
    assert '"self_status_check"' in TOOLS_SRC
    assert "how you are running" in TOOLS_SRC


def test_the_tool_answers_from_measurement_not_from_guessing():
    from friday.tools import ToolRegistry

    registry = object.__new__(ToolRegistry)

    answer = registry._self_status_check()

    assert answer
    assert "could not sense" not in answer


def test_the_tool_reports_the_interpretation_not_the_whole_dashboard():
    """§4's distinction: printing every metric is what nvidia-smi already
    does. What she should SAY is what it means and what is wrong."""
    body = TOOLS_SRC[TOOLS_SRC.index("def _self_status_check"):]
    body = body[:body.index("\n    def ", 10)]

    assert "report.describe()" in body
    assert "State.CRITICAL" in body and "State.PRESSURED" in body


def test_it_is_classified_as_a_state_tool_so_its_answer_becomes_a_belief():
    """"How am I running" is a claim about the world she is entitled to make,
    because she measured it."""
    from friday_core.cognition.observe import classify

    assert classify("self_status_check") == "state"


def test_a_sensing_failure_is_reported_rather_than_raised():
    """This runs inside a turn."""
    body = TOOLS_SRC[TOOLS_SRC.index("def _self_status_check"):]
    body = body[:body.index("\n    def ", 10)]

    assert "except Exception" in body
    assert "could not sense internal state" in body


def test_the_dashboard_can_read_it():
    main = (ROOT / "apps" / "api" / "main.py").read_text()
    handler = main[main.index('@app.get("/api/internal-sense")'):]
    handler = handler[:handler.index("\n@app.", 1)]

    assert "verify_dashboard_auth" in handler
    assert "sense().read()" in handler
    assert "as_dict()" in handler


# ── hearing ─────────────────────────────────────────────────────────────────

def test_a_deaf_microphone_is_critical_and_says_what_to_do():
    """Measured live: the device was open, every counter healthy, and she
    could not hear anything. "She never answers me" is what that looks like
    from the outside."""
    from friday_core.life.interoception import hearing
    from friday_core.realtime import capture as capture_module

    class Silent:
        def __init__(self, *a, **kw): self.callback = kw["callback"]
        def start(self): pass
        def stop(self): pass
        def close(self): pass

    stream = capture_module.CaptureStream(
        open_stream=lambda **kw: Silent(**kw), blocksize=8)
    capture_module.install(stream)
    try:
        stream.open()
        for _ in range(60):
            stream._on_audio(np.zeros((8, 1), dtype="float32"))

        reading = hearing()[0]

        assert reading.state is State.CRITICAL
        assert "unmuted" in reading.detail
    finally:
        capture_module.reset()


def test_hearing_is_not_reported_before_there_is_enough_audio():
    from friday_core.life.interoception import hearing
    from friday_core.realtime import capture as capture_module

    class Silent:
        def __init__(self, *a, **kw): pass
        def start(self): pass
        def stop(self): pass
        def close(self): pass

    stream = capture_module.CaptureStream(open_stream=lambda **kw: Silent(**kw))
    capture_module.install(stream)
    try:
        stream.open()
        assert hearing()[0].state is State.UNKNOWN
    finally:
        capture_module.reset()


def test_no_capture_device_means_nothing_to_say_about_hearing():
    from friday_core.life.interoception import hearing
    from friday_core.realtime import capture as capture_module

    capture_module.reset()

    assert hearing() == []


def test_a_deaf_microphone_reaches_the_user():
    """Deliberately NO correction: nothing FRIDAY can do about a muted
    microphone reaches it, and proposing one would stop the one case the user
    is supposed to hear about from ever being escalated."""
    from friday_core.life.drives import evaluate

    deviations = evaluate(BodyReport(readings=[
        Reading("hearing", 100.0, "% silent", State.CRITICAL,
                "the microphone is delivering digital silence", "capture")]))

    assert len(deviations) == 1
    assert deviations[0].corrections == []
    assert deviations[0].should_tell_the_user is True
