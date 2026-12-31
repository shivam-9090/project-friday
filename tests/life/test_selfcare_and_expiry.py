"""Closing the three exit criteria that were built and used by nothing.

    Phase 3, criterion 3 — a service degradation is detected and quietly
                           CORRECTED without user involvement.
    Phase 3, criterion 4 — trust varies by context.
    Phase 2, criterion 1 — every stored claim has origin, confidence,
                           evidence, and EXPIRY.

All three were the same shape: the mechanism was complete, tested, and nothing
in the running system used it. Detection proposed corrections nobody ran;
`set_context` was never called so the matrix was permanently UNKNOWN and
UNKNOWN had no rows; the bridge created every belief with `expires_at=None`.

Self-correction is the first place FRIDAY acts without being asked, so the
scope is deliberately the smallest thing that satisfies the criterion: R0
only, read-only, budgeted, never escalating, always recorded.
"""
from __future__ import annotations

import ast
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from friday_core import epistemics  # noqa: E402
from friday_core.cognition import bridge, ir  # noqa: E402
from friday_core.cognition import bus as bus_module  # noqa: E402
from friday_core.life import body as body_module  # noqa: E402
from friday_core.life.body import Faculty  # noqa: E402
from friday_core.life.budget import InitiativeBudget, Limit, Resource  # noqa: E402
from friday_core.life.drives import Correction, Drive, Severity, evaluate  # noqa: E402
from friday_core.life.drives import Deviation  # noqa: E402
from friday_core.life.interoception import BodyReport, Reading, State  # noqa: E402
from friday_core.life.selfcare import SelfCare, default_runner  # noqa: E402
from friday_core.life.trust import Context, detect_context  # noqa: E402


@pytest.fixture(autouse=True)
def _clean():
    epistemics.reset()
    bus_module.reset()
    body_module.reset()
    yield
    epistemics.reset()
    bus_module.reset()
    body_module.reset()


def _degraded():
    return evaluate(BodyReport(readings=[
        Reading("stt.latency", 2800.0, "ms", State.CRITICAL, "median of 12",
                "spans")]))


# ══ Phase 3 criterion 3 — quietly corrected ═════════════════════════════════

def test_a_degradation_is_acted_on_without_being_asked():
    ran = []
    care = SelfCare(runner=lambda c: ran.append(c.action) or "ok")

    attempts = care.attend(_degraded())

    assert len(attempts) == 1
    assert attempts[0].ok is True
    assert "resident in vram" in ran[0]


def test_the_user_is_never_told():
    """§3's example ends in recovery, not in a notification."""
    source = (ROOT / "friday_core" / "life" / "selfcare.py").read_text()
    names = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Attribute):
            names.add(node.attr)

    for forbidden in ("_speak", "say", "notify", "interrupt"):
        assert forbidden not in names


def test_a_deviation_meant_for_the_user_is_left_alone():
    """P3.2.2 already decided those are severe AND uncorrectable. Attempting
    something on one would be acting on a case defined by there being nothing
    to try."""
    ran = []
    care = SelfCare(runner=lambda c: ran.append(c) or "ok")
    escalating = Deviation(drive=Drive.SECURITY, severity=Severity.BREACH,
                           desired="within policy", observed="violated",
                           corrections=[])

    assert care.attend([escalating]) == []
    assert ran == []


# ── the scope is the safety ─────────────────────────────────────────────────

def test_only_r0_corrections_are_run():
    """Anything heavier goes through the trust matrix and the kernel. A
    corrector that authorised its own actions would be the second policy path
    this project has repeatedly refused to build."""
    care = SelfCare(runner=lambda c: "ok")

    assert care.actionable(Correction("look", "why", risk="R0")) is True
    assert care.actionable(Correction("restart", "why", risk="R1")) is False
    assert care.actionable(Correction("deploy", "why", risk="R3")) is False


def test_an_irreversible_correction_is_refused_even_at_r0():
    care = SelfCare(runner=lambda c: "ok")

    assert care.actionable(
        Correction("x", "y", risk="R0", reversible=False)) is False


def test_it_cannot_execute_anything_by_itself():
    """The runner is injected, which is the same discipline the drives module
    keeps, one layer further along."""
    source = (ROOT / "friday_core" / "life" / "selfcare.py").read_text()
    tree = ast.parse(source)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imported.update(a.name.split(".")[0] for a in node.names)

    assert "subprocess" not in imported
    assert "os" not in imported


def test_no_runner_means_nothing_happens():
    assert SelfCare().attend(_degraded()) == []


# ── every branch of the default runner reads ────────────────────────────────

def test_the_default_runner_only_reads():
    """A property of the function, not a promise about the drives table, so a
    correction added later cannot quietly widen it.

    Checked against the PARSED function rather than its text — the third time
    in this project a source-scanning test has tripped on the docstring
    explaining why the forbidden thing must not appear."""
    source = (ROOT / "friday_core" / "life" / "selfcare.py").read_text()
    function = next(n for n in ast.walk(ast.parse(source))
                    if isinstance(n, ast.FunctionDef)
                    and n.name == "default_runner")
    called = {n.func.attr for n in ast.walk(function)
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    called |= {n.func.id for n in ast.walk(function)
               if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}

    for forbidden in ("Popen", "run", "kill", "restart", "unload", "write",
                      "delete", "remove", "system"):
        assert forbidden not in called


def test_an_unimplemented_correction_says_so_rather_than_pretending():
    with pytest.raises(NotImplementedError):
        default_runner(Correction("do something nobody wrote a reader for", "x"))


def test_a_failing_correction_is_recorded_as_failed():
    care = SelfCare(runner=lambda c: (_ for _ in ()).throw(OSError("gone")))

    attempt = care.attend(_degraded())[0]

    assert attempt.ok is False
    assert "OSError" in attempt.result


# ── budgeted, and it must be ────────────────────────────────────────────────

def test_self_correction_is_budgeted():
    """A machine under pressure produces deviations continuously, and an
    unbudgeted corrector would respond to a busy GPU by adding work to it."""
    budget = InitiativeBudget([Limit(Resource.AUTONOMOUS_ACTION, 1)])
    care = SelfCare(runner=lambda c: "ok", budget=budget, cooldown=0)

    first = care.attend(_degraded())
    second = care.attend(_degraded())

    assert len(first) == 1
    assert second == []
    assert care.refused == 1


def test_the_same_correction_is_not_retried_immediately():
    """A deviation that persists is one to escalate, not to grind at."""
    ran = []
    care = SelfCare(runner=lambda c: ran.append(c.action) or "ok")

    care.attend(_degraded())
    care.attend(_degraded())

    assert len(set(ran)) == 2      # it moved on rather than repeating


# ── recorded ────────────────────────────────────────────────────────────────

def test_every_attempt_reaches_the_bus_with_its_cause():
    """"Why did she run docker ps at 3am" has to be answerable. An autonomous
    action nobody can reconstruct is indistinguishable from a bug."""
    care = SelfCare(runner=lambda c: "ok")

    care.attend(_degraded())

    events = bus_module.bus().recent()
    assert events[-1].type is ir.EventType.ACTION
    assert events[-1].entity == "friday.selfcare.availability"
    assert events[-1].detail


def test_attempts_are_countable():
    care = SelfCare(runner=lambda c: "ok")
    care.attend(_degraded())

    stats = care.stats()

    assert stats["attempts"] == 1
    assert stats["succeeded"] == 1


def test_the_voice_loop_attends_to_itself():
    source = (ROOT / "backend" / "friday" / "assistant.py").read_text()

    assert "self._attend_to_self()" in source
    body = source[source.index("def _attend_to_self"):]
    body = body[:body.index("\n    def ", 10)]
    assert "except Exception" in body
    assert "_SELFCARE_INTERVAL" in body


def test_it_does_not_run_on_every_turn():
    """Sensing costs something, and a self-model that slows the system down to
    observe it is measuring something it caused."""
    from friday.assistant import Baymax

    assert Baymax._SELFCARE_INTERVAL >= 30


# ══ Phase 3 criterion 4 — trust varies by context ═══════════════════════════

def test_the_context_is_detected_from_the_body():
    """The body schema is already the answer to "which devices do I have", and
    asking twice would give two answers."""
    body = body_module.body()
    body.attach(Faculty.HANDS, "office-pc")

    context, why = detect_context()

    assert context is Context.OFFICE
    assert "office-pc" in why


def test_only_mobile_devices_reads_as_outside():
    body_module.body().attach(Faculty.HEARING, "moto-g54")

    assert detect_context()[0] is Context.OUTSIDE


def test_no_devices_is_unknown_not_a_guess():
    assert detect_context() == (Context.UNKNOWN, "no devices attached")


def test_an_unplaced_machine_is_unknown_rather_than_outside():
    """"Outside" is a guess, and a wrong guess grants or denies permissions
    silently."""
    body_module.body().attach(Faculty.HANDS, "some-laptop")

    context, why = detect_context()

    assert context is Context.UNKNOWN
    assert "no place" in why


def test_a_place_is_named_not_inferred_from_a_hostname():
    """Guessing a location from a hostname is how a laptop taken home keeps
    office permissions."""
    from friday_core.life.trust import PLACE_DEVICES

    assert "office-pc" in PLACE_DEVICES


def test_nightops_needs_both_the_job_and_the_hour():
    import datetime

    noon = datetime.datetime(2026, 8, 15, 12, 0)
    night = datetime.datetime(2026, 8, 15, 3, 0)
    body_module.body().attach(Faculty.HANDS, "office-pc")

    assert detect_context(now=noon, nightops=True)[0] is Context.OFFICE
    assert detect_context(now=night, nightops=True)[0] is Context.NIGHTOPS
    assert detect_context(now=night, nightops=False)[0] is Context.OFFICE


def test_a_broken_body_schema_is_unknown_not_permissive():
    import friday_core.life.body as body_mod

    original = body_mod.body
    body_mod.body = lambda: (_ for _ in ()).throw(RuntimeError("gone"))
    try:
        assert detect_context()[0] is Context.UNKNOWN
    finally:
        body_mod.body = original


# ══ Phase 2 criterion 1 — expiry ════════════════════════════════════════════

def test_a_belief_from_a_tool_now_expires():
    bridge.install()

    bus_module.publish(ir.observation("service.redis", "responding", "tool.docker"))

    entry = epistemics.ledger().entries()[0]
    assert entry.expires_in is not None
    assert 0 < entry.expires_in <= 300


def test_the_lifetime_reflects_how_fast_the_thing_changes():
    """Not how much the source is trusted — those are different questions, and
    the ledger already has a separate field for the second one."""
    assert bridge.lifetime_of("service.redis.health") == 300.0
    assert bridge.lifetime_of("user.shivam") is None
    assert bridge.lifetime_of("build.apk-17") is None


def test_an_unmatched_claim_expires_rather_than_never():
    """A claim that cannot be re-verified going stale costs a re-check; one
    that never expires is acted on forever, and Phase 2's whole argument is
    that the second failure is the expensive one."""
    assert bridge.lifetime_of("something.new") == bridge.DEFAULT_LIFETIME
    assert bridge.DEFAULT_LIFETIME is not None


def test_re_observing_restarts_the_clock():
    """Otherwise a belief checked every minute would still expire on the
    schedule of its first observation, and the most actively verified claims
    would go stale first."""
    bridge.install()
    bus_module.publish(ir.observation("service.redis", "up", "tool.docker"))
    belief = epistemics.graph().beliefs()[0]
    belief.expires_at = time.time() + 1

    bus_module.publish(ir.observation("service.redis", "up", "tool.docker"))

    assert belief.expires_at > time.time() + 200


def test_a_durable_fact_still_does_not_expire():
    bridge.install()

    bus_module.publish(ir.observation("user.shivam", "prefers dark mode", "user"))

    assert epistemics.ledger().entries()[0].expires_in is None


def test_every_stored_claim_now_has_all_four_fields():
    """Criterion 1, in one test."""
    bridge.install()
    bus_module.publish(ir.observation("service.redis", "responding", "tool.docker"))

    entry = epistemics.ledger().entries()[0]

    assert entry.authority                      # origin
    assert entry.confidence > 0                 # confidence
    assert entry.why                            # evidence
    assert entry.expires_in is not None         # expiry


# ── the body has to exist for any of it to work ─────────────────────────────

ASSISTANT_SRC = (ROOT / "backend" / "friday" / "assistant.py").read_text()


def test_the_assistant_tells_the_body_what_devices_it_has():
    """Without this the body is empty, every faculty reads as impaired, and
    the context detector has nothing to work from."""
    assert "_body().attach(Faculty.HANDS, _device)" in ASSISTANT_SRC


def test_the_context_is_updated_on_the_voice_loop():
    assert "self._update_context()" in ASSISTANT_SRC
    body = ASSISTANT_SRC[ASSISTANT_SRC.index("def _update_context"):]
    body = body[:body.index("\n    def ", 10)]
    assert "trust().set_context(context)" in body
    assert "except Exception" in body


def test_all_three_run_before_the_turn_not_during_it():
    """Sensing, correcting and locating are bookkeeping. Doing them inside a
    turn puts them in the latency budget the whole of Phase 1 was spent
    defending."""
    tick = ASSISTANT_SRC[ASSISTANT_SRC.index("    def tick(self)"):]
    tick = tick[:tick.index("start_trace(")]

    for call in ("_deliver_mission_reports()", "_attend_to_self()",
                 "_update_context()"):
        assert call in tick


# ── found by booting it, not by testing it ──────────────────────────────────

def test_opening_an_app_is_never_blocked_by_context():
    """Caught by running the real thing. §9 marks "open VS Code" as N/A
    outside, and encoding that as an AUTHORISATION propagated to UNKNOWN as
    the strictest cell, made open_app R3, and reintroduced exactly the bug
    that once made "open youtube" do nothing.

    Whether a desktop exists is the capability graph's question. This table is
    only about authority."""
    from friday_core.life.trust import TrustMatrix

    matrix = TrustMatrix()

    for context in Context:
        ruling = matrix.rule("open_app", "R1", context)
        assert ruling.effective_risk in ("R0", "R1"), context


def test_the_context_is_set_at_startup_not_only_on_a_voice_tick():
    """The text path never ticks, so without this the context stayed UNKNOWN
    for typed and phone turns — and UNKNOWN is deliberately the strictest
    column."""
    source = (ROOT / "backend" / "friday" / "assistant.py").read_text()
    init = source[source.index("def __init__"):source.index("    def tick(self)")]

    assert "self._update_context()" in init


def test_the_bridge_is_installed_at_startup():
    """Measured live and found missing: tool calls published to the bus and
    NOTHING subscribed, so every belief the epistemic layer was built to hold
    was never written."""
    source = (ROOT / "backend" / "friday" / "assistant.py").read_text()

    assert "install_bridge()" in source


def test_duplicate_notes_are_recalled_once():
    """Measured live: "what time is it" retrieved four notes, two of them
    identical statements that her name is friday, and she answered "i'm
    friday" instead of the time. One fact retrieved twice outvoted a
    measurement taken once."""
    from friday_core.epistemics.firewall import screen_recalled

    rendered, _ = screen_recalled([
        "# Friday Name\n\nmy name is friday",
        "# My Name\n\nmy name is friday",
        "# friday project\n\nbuilding a jarvis assistant",
    ])

    assert len(rendered) == 2


def test_the_recall_preamble_states_precedence():
    """A note is something someone wrote once; a tool result is a measurement
    taken just now, and the prompt was presenting them at the same weight."""
    from friday_core.epistemics.firewall import RECALL_PREAMBLE

    assert "outranks these notes" in RECALL_PREAMBLE
    assert "answer with what the tool returned" in RECALL_PREAMBLE
