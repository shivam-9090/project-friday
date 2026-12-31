"""P0.5.3 — `friday doctor`.

Acceptance criteria from plan.exucation.md:

    with the backend running and one induced failure, `friday doctor` reports
    it with the correct component. Additionally: `friday doctor` must detect
    the Incident D condition (model partially resident in VRAM).

The second one is why this task exists at all. Incident D degraded replies
from ~9s to 50s+ for an unrelated reason (another job holding 21.8GB of VRAM),
and nothing anywhere reported a problem — startup logged "brain resident in
vram" while 42% of the model ran on the CPU.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT))

from tests.conftest import needs_old_history  # noqa: E402
from friday_core.observability import start_trace  # noqa: E402
from friday_core.observability.doctor import (  # noqa: E402
    DEGRADED,
    DOWN,
    HEALTHY,
    UNKNOWN,
    ComponentHealth,
    check_api,
    check_model,
    check_stage_from_traces,
    diagnose_last_turn,
    main,
    ollama_residency,
    report,
    turn_stats,
)
from friday_core.observability.errors import FridayError  # noqa: E402
from friday_core.observability.incidents import store as incident_store  # noqa: E402
from friday_core.observability.spans import collector, fail, span  # noqa: E402


@pytest.fixture(autouse=True)
def _clean():
    collector().clear()
    incident_store().clear()
    yield
    collector().clear()
    incident_store().clear()


def _ok_response(payload):
    response = MagicMock()
    response.status_code = 200
    response.raise_for_status.return_value = None
    response.json.return_value = payload
    return response


def _turn(outcome="spoken", failure=None, stage="tts.synthesize"):
    with start_trace():
        with span("voice.turn", component="assistant") as t:
            with span("stt.transcribe", component="stt"):
                pass
            with span(stage, component=stage.split(".")[0]):
                if failure:
                    fail(failure, "induced for the test")
            t.set(outcome=outcome, had_speech_text=True,
                  audio_delivered=(failure is None))


# ── Incident D: the model quietly running on the CPU ────────────────────────

def test_partial_vram_residency_is_reported_as_degraded():
    """The Incident D condition. Nothing errored; replies were just 5x slower."""
    with patch("friday_core.observability.doctor.requests.get") as get:
        get.side_effect = [
            _ok_response({"models": [{"name": "gpt-oss:20b"}]}),
            _ok_response({"models": [{"name": "gpt-oss:20b",
                                      "size": 14_000_000_000,
                                      "size_vram": 8_200_000_000}]}),
        ]
        components = check_model()

    model = next(c for c in components if c.name == "Model")
    assert model.status == DEGRADED
    # 8.2/14.0 = 58.6% -> 59%. The live incident measured 58% because
    # ollama's real figures differed slightly; the band is what matters.
    assert "59% in VRAM" in model.detail
    assert "CPU" in model.detail
    assert "slower" in model.detail


def test_a_fully_resident_model_is_healthy():
    with patch("friday_core.observability.doctor.requests.get") as get:
        get.side_effect = [
            _ok_response({"models": [{"name": "gpt-oss:20b"}]}),
            _ok_response({"models": [{"name": "gpt-oss:20b",
                                      "size": 14_000_000_000,
                                      "size_vram": 14_000_000_000}]}),
        ]
        components = check_model()

    assert next(c for c in components if c.name == "Model").status == HEALTHY


def test_an_unreachable_model_host_is_down_not_an_exception():
    """A doctor that crashes when something is broken is useless exactly when
    it is needed."""
    with patch("friday_core.observability.doctor.requests.get",
               side_effect=OSError("connection refused")):
        components = check_model()

    assert components[0].status == DOWN


def test_residency_of_an_unlisted_model_is_unknown():
    with patch("friday_core.observability.doctor.requests.get",
               return_value=_ok_response({"models": [{"name": "other"}]})):
        assert ollama_residency("http://x", "gpt-oss:20b") is None


def test_residency_never_raises():
    with patch("friday_core.observability.doctor.requests.get",
               side_effect=RuntimeError("boom")):
        assert ollama_residency("http://x", "gpt-oss:20b") is None


def test_the_brain_and_the_doctor_share_one_implementation():
    """Two copies of "is the model on the GPU?" drifting apart is the bug
    class this codebase keeps paying for."""
    source = (ROOT / "backend" / "friday" / "brain.py").read_text()
    assert "from friday_core.observability.doctor import ollama_residency" in source


# ── an induced failure is reported with the right component ─────────────────

def test_an_induced_failure_is_reported_with_the_correct_component():
    for _ in range(3):
        _turn()
    _turn(outcome="silent_failure", failure=FridayError.TTS_001)

    text = report(probes=[])

    assert "TTS-001" in text
    assert "tts.py" in text or "tts" in text.lower()
    assert "Top failure" in text


def test_a_healthy_run_reports_no_top_failure():
    for _ in range(3):
        _turn()

    text = report(probes=[])

    assert "Top failure" not in text
    assert "everything important is healthy" in text


def test_the_verdict_names_what_is_unhealthy():
    text = report(probes=[lambda: ComponentHealth("Redis", DOWN, "refused")])

    assert "Redis is down" in text


def test_a_probe_that_raises_does_not_break_the_report():
    def broken():
        raise RuntimeError("probe exploded")

    text = report(probes=[broken])

    assert "FRIDAY DIAGNOSTIC" in text
    assert "probe exploded" in text


# ── turn statistics come from traces, not impressions ───────────────────────

def test_turn_statistics_count_outcomes():
    _turn()
    _turn()
    _turn(outcome="ignored")
    _turn(outcome="silent_failure", failure=FridayError.OUT_004)

    stats = turn_stats()

    assert stats.total == 4
    assert stats.successful == 2
    assert stats.ignored == 1
    assert stats.failed == 1


def test_the_top_failure_is_the_most_frequent_one():
    _turn(outcome="silent_failure", failure=FridayError.TTS_001)
    _turn(outcome="silent_failure", failure=FridayError.TTS_001)
    _turn(outcome="silent_failure", failure=FridayError.OUT_003,
          stage="audio.playback")

    stats = turn_stats()

    assert stats.top_failure is FridayError.TTS_001
    assert stats.top_failure_count == 2


def test_statistics_are_limited_to_the_recent_window():
    for _ in range(10):
        _turn()

    assert turn_stats(limit=4).total == 4


def test_latency_percentiles_are_reported():
    for _ in range(5):
        _turn()

    stats = turn_stats()

    assert stats.p50_ms >= 0
    assert stats.p95_ms >= stats.p50_ms


def test_no_turns_is_stated_plainly_rather_than_shown_as_zeros():
    assert "No turns recorded yet." in report(probes=[])


# ── stage health from recorded behaviour ────────────────────────────────────

def test_a_stage_with_no_failures_is_healthy():
    for _ in range(3):
        _turn()

    health = check_stage_from_traces("STT", "stt.", collector().spans())

    assert health.status == HEALTHY
    assert "calls" in health.detail


def test_an_occasionally_failing_stage_is_degraded():
    for _ in range(9):
        _turn()
    _turn(outcome="silent_failure", failure=FridayError.TTS_001)

    health = check_stage_from_traces("TTS", "tts.", collector().spans())

    assert health.status == DEGRADED
    assert "failures" in health.detail


def test_a_mostly_failing_stage_is_down():
    for _ in range(3):
        _turn(outcome="silent_failure", failure=FridayError.TTS_001)

    assert check_stage_from_traces("TTS", "tts.", collector().spans()).status == DOWN


def test_a_stage_with_no_activity_is_unknown_not_healthy():
    """Absence of evidence is not evidence of health."""
    health = check_stage_from_traces("TTS", "tts.", [])

    assert health.status == UNKNOWN


# ── --turn last ─────────────────────────────────────────────────────────────

def test_turn_last_explains_the_most_recent_failure():
    _turn()
    _turn(outcome="silent_failure", failure=FridayError.TTS_001)

    text = diagnose_last_turn()

    assert "TTS-001" in text
    assert "Evidence:" in text


def test_turn_last_with_no_turns_says_so():
    assert "No turns recorded" in diagnose_last_turn()


# ── the API probe ───────────────────────────────────────────────────────────

def test_a_live_api_is_healthy():
    with patch("friday_core.observability.doctor.requests.get",
               return_value=_ok_response({"status": "alive"})):
        assert check_api().status == HEALTHY


def test_a_dead_api_is_down():
    with patch("friday_core.observability.doctor.requests.get",
               side_effect=OSError("refused")):
        assert check_api().status == DOWN


# ── the CLI ─────────────────────────────────────────────────────────────────

def test_the_cli_runs_and_reports(capsys):
    _turn()
    with patch("friday_core.observability.doctor.requests.get",
               side_effect=OSError("offline")):
        code = main([])

    assert code == 0
    assert "FRIDAY DIAGNOSTIC" in capsys.readouterr().out


def test_the_cli_can_diagnose_the_last_turn(capsys):
    _turn(outcome="silent_failure", failure=FridayError.TTS_001)

    assert main(["--turn", "last"]) == 0
    assert "TTS-001" in capsys.readouterr().out


def test_the_cli_voice_mode_shows_only_pipeline_stages(capsys):
    _turn()

    assert main(["--voice"]) == 0
    out = capsys.readouterr().out
    assert "STT" in out and "TTS" in out
    assert "Model host" not in out


# ── the verdict must not claim health it cannot demonstrate ─────────────────

def test_the_verdict_reports_failed_turns_even_when_every_probe_is_green():
    """Regression: with all components healthy, the verdict said "everything
    important is healthy" while 3 of the last 16 turns had failed. That is the
    same false-health claim as logging "brain resident in vram" for a model
    running half on the CPU."""
    for _ in range(12):
        _turn()
    for _ in range(3):
        _turn(outcome="silent_failure", failure=FridayError.TTS_001)

    text = report(probes=[lambda: ComponentHealth("Runtime", HEALTHY, "ok")])

    assert "everything important is healthy" not in text
    assert "3 of the last 15 turns failed" in text
    assert "TTS-001" in text


def test_a_genuinely_clean_run_still_reports_healthy():
    for _ in range(5):
        _turn()

    text = report(probes=[lambda: ComponentHealth("Runtime", HEALTHY, "ok")])

    assert "everything important is healthy" in text


def test_turns_that_were_merely_not_addressed_do_not_count_as_failures():
    """An echo or a dropped wake word is not a fault."""
    for _ in range(5):
        _turn()
    _turn(outcome="ignored")

    assert "everything important is healthy" in report(
        probes=[lambda: ComponentHealth("Runtime", HEALTHY, "ok")])


# ── "why didn't that work" must find the failure, not the last noise ────────

def test_why_didnt_that_work_skips_an_intervening_ignored_turn():
    """Asking the question is itself preceded by whatever the microphone
    picked up. An echo landing in between must not turn "why did that fail?"
    into "that one went through normally"."""
    from friday_core.observability.analyzer import analyze_last_failure

    _turn(outcome="silent_failure", failure=FridayError.TTS_001)
    _turn(outcome="ignored")          # an echo, arriving after the failure

    diagnosis = analyze_last_failure()

    assert diagnosis is not None
    assert diagnosis.primary_failure is FridayError.TTS_001


def test_turn_last_still_means_the_literal_last_turn():
    """`--turn last` is a different question from "why did that fail" and must
    keep answering the one it was asked."""
    _turn(outcome="silent_failure", failure=FridayError.TTS_001)
    _turn(outcome="ignored")

    assert "completed normally" in diagnose_last_turn()


def test_with_nothing_failing_the_honest_answer_is_still_reachable():
    from friday_core.observability.analyzer import analyze_last_failure

    _turn()

    diagnosis = analyze_last_failure()

    assert diagnosis is not None
    assert diagnosis.failed is False


# ── regression detection surfaced in the report ─────────────────────────────

@needs_old_history
def test_the_report_names_the_commit_when_the_success_rate_falls():
    """"When did this start?" is the immediate next question after "what is
    failing?", so the doctor answers it without being asked."""
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.append(str(ROOT / "tests"))
    from observability.test_regression_detection import _history

    spans = _history("c908dea~1", "c908dea")
    with patch("friday_core.observability.doctor.collector") as coll:
        coll.return_value.spans.return_value = spans
        text = report(probes=[])

    assert "Regression began between" in text
    assert "backend/friday/tts.py" in text
    assert "success rate fell on" in text


def test_a_clean_history_adds_no_regression_noise():
    for _ in range(5):
        _turn()

    assert "Regression began" not in report(probes=[])


def test_the_cli_has_a_regression_flag(capsys):
    assert main(["--regression"]) == 0
    out = capsys.readouterr().out
    # Either a verdict or an honest refusal — never silence.
    assert "regression" in out.lower() or "turns" in out.lower()
