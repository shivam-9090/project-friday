"""P0.6.1 — the trace viewer's API.

Acceptance criterion from plan.exucation.md:

    a failed turn is diagnosable from the UI alone, without reading a log file.

"Diagnosable from the UI alone" means the payload has to carry everything a
person needs: the stages and their durations, which one failed, the verdict,
the evidence behind it, and where to look. If any of those requires a log
file, the endpoint has failed its purpose — that was the actual cost of every
incident on 2026-08-09.

These test the data layer the endpoints serve. The endpoint wiring itself is
exercised by the live check in the commit message rather than here, because
importing apps.api.main pulls in the whole control plane (Redis, Postgres) and
these assertions are about the payload, not the transport.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT))

from friday_core.observability import start_trace  # noqa: E402
from friday_core.observability.analyzer import analyze  # noqa: E402
from friday_core.observability.errors import FridayError  # noqa: E402
from friday_core.observability.explain import explain  # noqa: E402
from friday_core.observability.incidents import store as incident_store  # noqa: E402
from friday_core.observability.spans import (  # noqa: E402
    collector, fail, span, trace_summary)


@pytest.fixture(autouse=True)
def _clean():
    collector().clear()
    incident_store().clear()
    yield
    collector().clear()
    incident_store().clear()


def _failing_turn():
    with start_trace() as ctx:
        with span("voice.turn", component="assistant") as t:
            with span("audio.capture", component="audio") as c:
                c.set(frames=16000)
            with span("stt.transcribe", component="stt") as st:
                st.set(chars=24)
            with span("llm.generate", component="brain") as g:
                g.set(content_chars=0)
                fail(FridayError.LLM_004, "num_predict=110 exhausted")
            with span("tts.synthesize", component="tts"):
                fail(FridayError.TTS_003, "stream never fed")
            t.set(outcome="silent_failure", had_speech_text=True,
                  audio_delivered=False)
    return ctx.trace_id


def _payload(trace_id):
    """What GET /api/traces/{id} assembles."""
    spans = collector().spans(trace_id)
    diagnosis = analyze(trace_id, spans=spans)
    return {
        "summary": trace_summary(trace_id),
        "diagnosis": diagnosis.to_dict(),
        "explanation": explain(diagnosis).text,
        "incidents": [i.to_dict() for i in incident_store().all(trace_id)],
    }


# ── everything needed to diagnose, without a log file ───────────────────────

def test_the_payload_carries_every_stage_with_timing_and_status():
    payload = _payload(_failing_turn())

    names = [s["name"] for s in payload["summary"]["spans"]]
    assert names == ["voice.turn", "audio.capture", "stt.transcribe",
                     "llm.generate", "tts.synthesize"]
    for s in payload["summary"]["spans"]:
        assert s["duration_ms"] is not None
        assert s["status"]


def test_the_payload_names_the_root_cause_not_the_last_symptom():
    payload = _payload(_failing_turn())

    assert payload["diagnosis"]["code"] == "LLM-004"
    assert "TTS-003" in payload["diagnosis"]["cascade"]


def test_the_payload_carries_the_evidence_behind_the_verdict():
    payload = _payload(_failing_turn())

    assert payload["diagnosis"]["evidence"]
    assert any("num_predict" in e or "detail=" in e
               for e in payload["diagnosis"]["evidence"])


def test_the_payload_says_where_to_look():
    payload = _payload(_failing_turn())

    assert "brain" in payload["diagnosis"]["responsible_component"]


def test_the_payload_carries_a_plain_language_explanation():
    payload = _payload(_failing_turn())

    assert "LLM-004" in payload["explanation"]
    assert len(payload["explanation"]) > 20


def test_the_explanation_is_deterministic_so_the_viewer_survives_a_dead_model():
    """The viewer must stay useful when the model is exactly what is broken."""
    payload = _payload(_failing_turn())

    assert payload["explanation"] == explain(
        analyze(payload["summary"]["trace_id"])).text


def test_each_span_says_which_function_produced_it():
    payload = _payload(_failing_turn())

    generate = next(s for s in payload["summary"]["spans"]
                    if s["name"] == "llm.generate")
    assert generate["function"]
    assert generate["git_commit"]


def test_a_healthy_turn_is_reported_as_healthy():
    with start_trace() as ctx:
        with span("voice.turn", component="assistant") as t:
            t.set(outcome="spoken", had_speech_text=True, audio_delivered=True)

    payload = _payload(ctx.trace_id)

    assert payload["diagnosis"]["failed"] is False
    assert "normally" in payload["explanation"]


def test_invariant_incidents_reach_the_viewer():
    """The silent-turn class produces no span error at all — if incidents were
    dropped from the payload the UI would show a clean trace for a failed
    turn."""
    from friday_core.observability.invariants import InvariantChecker

    with start_trace() as ctx:
        with span("voice.turn", component="assistant") as t:
            t.set(outcome="spoken", had_speech_text=True, audio_delivered=False)
    InvariantChecker().check(
        next(s for s in collector().spans(ctx.trace_id) if s.name == "voice.turn"))

    payload = _payload(ctx.trace_id)

    assert payload["incidents"]
    assert payload["incidents"][0]["code"] == "OUT-004"


# ── the list view ───────────────────────────────────────────────────────────

def _list(failed_only=False, limit=50):
    spans = collector().spans()
    turns = sorted([s for s in spans if s.name == "voice.turn"],
                   key=lambda s: s.start_ns, reverse=True)[:limit]
    out = []
    for turn in turns:
        d = analyze(turn.trace_id,
                    spans=[s for s in spans if s.trace_id == turn.trace_id])
        if failed_only and not d.failed:
            continue
        out.append({"trace_id": turn.trace_id, "failed": d.failed,
                    "code": d.primary_failure.code if d.primary_failure else None})
    return out


def test_the_list_is_newest_first():
    first = _failing_turn()
    second = _failing_turn()

    assert [t["trace_id"] for t in _list()] == [second, first]


def test_the_list_can_show_failures_only():
    with start_trace():
        with span("voice.turn", component="assistant") as t:
            t.set(outcome="spoken", had_speech_text=True, audio_delivered=True)
    _failing_turn()

    assert len(_list()) == 2
    assert len(_list(failed_only=True)) == 1


def test_each_row_carries_its_verdict_so_the_list_is_scannable():
    _failing_turn()

    assert _list()[0]["code"] == "LLM-004"


# ── the page itself ─────────────────────────────────────────────────────────

def test_the_dashboard_has_a_black_box_panel():
    html = (ROOT / "apps" / "api" / "dashboard.html").read_text()

    assert 'id="panel-blackbox"' in html
    assert "switchView('blackbox'" in html
    assert "function loadTraces" in html
    assert "function renderTrace" in html


def test_the_viewer_escapes_everything_it_renders():
    """Span names, error details and evidence all originate outside the page."""
    html = (ROOT / "apps" / "api" / "dashboard.html").read_text()
    # "function renderTrace" is a PREFIX of "function renderTraceList", which
    # is defined first — matching on it grabbed the wrong function entirely.
    start = html.index("function renderTrace(data)")
    body = html[start:start + 2500]

    # Match the opening of the call, not an exact string — real call sites
    # carry defaults, e.g. esc(data.explanation||"").
    for field in ("sp.name", "d.code", "d.description", "data.explanation"):
        assert f"esc({field}" in body, f"{field} is rendered unescaped"
        # and it must never be interpolated raw
        assert f"+{field}+" not in body, f"{field} is also interpolated raw"


def test_the_endpoints_exist():
    main = (ROOT / "apps" / "api" / "main.py").read_text()

    assert '@app.get("/api/traces")' in main
    assert '@app.get("/api/traces/{trace_id}")' in main
    assert '@app.get("/api/doctor")' in main


@pytest.mark.parametrize("route", ['@app.get("/api/traces")',
                                   '@app.get("/api/traces/{trace_id}")',
                                   '@app.get("/api/doctor")'])
def test_the_trace_endpoints_require_auth(route):
    """They expose transcript-adjacent metadata and internal component names.

    Checked per ROUTE rather than by counting occurrences in a span of the
    file: the count broke the moment an unrelated endpoint was added between
    two landmarks, which made a security test fail for a reason that had
    nothing to do with security.
    """
    main = (ROOT / "apps" / "api" / "main.py").read_text()
    handler = main[main.index(route):]
    handler = handler[:handler.index("\n@app.", 1)]

    assert "verify_dashboard_auth" in handler
