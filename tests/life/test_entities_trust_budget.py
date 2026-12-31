"""P3.3.2 / P3.3.3 / P3.3.4 — object permanence, context authority, and L7.

Acceptance criteria from plan.exucation.md:

    P3.3.2: after a 20-minute absence, "where were we?" resolves to entities,
            not to chat scrollback.
    P3.3.3: the same capability requires different authorisation by context,
            enforced by the existing policy engine rather than a parallel one.
    P3.3.4: exceeding a budget blocks further autonomous action and records
            why. Budgets are observable in the dashboard.

§13's last line is the whole of the first: "**Not just strings from old chat
messages.**" Chat scrollback answers "what did we say"; an entity graph
answers "what exists". Those give different answers to the same question, and
only one is still true after twenty minutes — the conversation about the APK
build is a fixed record of the past, while the build either finished or did
not.

P3.3.3's "rather than a parallel one" is the constraint that shapes it. A
second gate would eventually disagree with the first, and the one that
disagrees is always the one standing in front of the dangerous action.
"""
from __future__ import annotations

import ast
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from friday_core.life.budget import (  # noqa: E402
    DEFAULTS, InitiativeBudget, Limit, Resource)
from friday_core.life.entities import (  # noqa: E402
    STALE_AFTER, EntityGraph, Kind, Status)
from friday_core.life.trust import (  # noqa: E402
    Authorisation, Context, TrustMatrix, _rank)

MINUTE = 60.0


# ══ P3.3.2 object permanence ════════════════════════════════════════════════

def _workspace() -> EntityGraph:
    """§13's own example."""
    graph = EntityGraph()
    graph.note("PROJECT FRIDAY", kind=Kind.PROJECT)
    graph.note("mobile-voice", kind=Kind.BRANCH, parent="PROJECT FRIDAY")
    graph.note("APK candidate #17", kind=Kind.BUILD, parent="mobile-voice",
               detail="testing on moto g54")
    graph.note("moto-g54", kind=Kind.DEVICE)
    graph.note("false interruption", kind=Kind.ISSUE, status=Status.PAUSED,
               parent="PROJECT FRIDAY")
    return graph


def _away(graph, seconds):
    for entity in graph.all():
        entity.touched_at -= seconds
    return graph


def test_twenty_minutes_away_and_everything_is_still_there():
    graph = _away(_workspace(), 20 * MINUTE)

    answer = graph.where_were_we()

    assert "5 thing(s) open" in answer
    assert "APK candidate #17" in answer
    assert "mobile-voice" in answer


def test_the_answer_is_objects_not_a_transcript():
    """§13, verbatim: not just strings from old chat messages."""
    graph = _away(_workspace(), 20 * MINUTE)

    answer = graph.where_were_we()

    assert "build APK candidate #17 — active (testing on moto g54)" in answer
    assert "last touched 20m ago" in answer


def test_paused_work_is_surfaced_specifically():
    """The state scrollback is worst at reconstructing, and the most likely
    answer to "where were we"."""
    graph = _away(_workspace(), 20 * MINUTE)

    assert "1 paused" in graph.where_were_we()


def test_an_entity_is_updated_not_appended():
    """"APK candidate #17" is ONE object whose status moves. Three notes in a
    vault about it would be three claims to reconcile, and this project has
    seen what reconciling accumulated notes gets you."""
    graph = EntityGraph()
    graph.note("APK candidate #17", kind=Kind.BUILD, detail="building")
    graph.note("APK candidate #17", detail="testing on moto g54")
    graph.note("APK candidate #17", status=Status.FAILED, detail="crashed on boot")

    assert len(graph.of_kind(Kind.BUILD)) == 1
    assert graph.get("APK candidate #17").status is Status.FAILED


def test_finished_things_are_not_still_open():
    graph = _workspace()
    graph.note("APK candidate #17", status=Status.DONE)

    assert "APK candidate #17" not in graph.where_were_we()


def test_stale_is_not_deleted():
    """Forgetting it means "where were we?" silently loses the branch you
    abandoned on Friday."""
    graph = _away(_workspace(), STALE_AFTER + 60)

    assert graph.where_were_we() == "nothing is open."
    assert len(graph.all()) == 5
    assert graph.get("mobile-voice").effective_status() is Status.STALE


def test_touching_something_stale_makes_it_current_again():
    """Staleness is a function of time, not a verdict it has to be released
    from."""
    graph = _away(_workspace(), STALE_AFTER + 60)

    graph.touch("mobile-voice")

    assert graph.get("mobile-voice").effective_status() is Status.ACTIVE


def test_the_hierarchy_is_navigable():
    graph = _workspace()

    assert [e.name for e in graph.children_of("PROJECT FRIDAY")] == [
        "false interruption", "mobile-voice"]


def test_where_something_came_from_is_recorded():
    """The same discipline as evidence: "how do I know about this?" has to be
    answerable."""
    graph = EntityGraph()
    graph.note("APK candidate #17", kind=Kind.BUILD, source="tool.gradle")

    assert graph.get("APK candidate #17").source == "tool.gradle"


def test_nothing_open_says_so():
    assert EntityGraph().where_were_we() == "nothing is open."


def test_forgetting_is_deliberate_and_separate_from_staleness():
    graph = _workspace()

    assert graph.forget("moto-g54") is True
    assert graph.get("moto-g54") is None
    assert graph.forget("moto-g54") is False


def test_the_graph_serialises():
    payload = _away(_workspace(), 20 * MINUTE).as_dict()

    assert len(payload["entities"]) == 5
    assert "APK candidate #17" in payload["current"]


# ══ P3.3.3 trust matrix ═════════════════════════════════════════════════════

def test_the_same_capability_differs_by_context():
    """§9's own row: restart dev container is ASK at home, AUTO at the
    office."""
    matrix = TrustMatrix()

    home = matrix.rule("restart_dev_container", "R1", Context.HOME)
    office = matrix.rule("restart_dev_container", "R1", Context.OFFICE)

    assert home.authorisation is Authorisation.ASK
    assert office.authorisation is Authorisation.AUTO
    assert home.effective_risk == "R2"
    assert office.effective_risk == "R1"


def test_it_is_expressed_as_risk_for_the_existing_gate():
    """"Enforced by the existing policy engine rather than a parallel one." A
    second gate would eventually disagree, and the one that disagrees is
    always the one in front of the dangerous action."""
    source = (ROOT / "friday_core" / "life" / "trust.py").read_text()
    methods = {n.name for n in ast.walk(ast.parse(source))
               if isinstance(n, ast.FunctionDef)}

    for forbidden in ("enforce", "block", "authorise", "authorize", "execute"):
        assert forbidden not in methods


def test_the_tool_registry_applies_it_before_its_own_gate():
    source = (ROOT / "backend" / "friday" / "tools.py").read_text()

    assert source.index("trust().rule(name, risk)") < source.index(
        "REQUIRES_CONFIRMATION")


def test_a_context_failure_never_blocks_a_call():
    source = (ROOT / "backend" / "friday" / "tools.py").read_text()
    section = source[source.index("from friday_core.life.trust import trust"):]

    assert "except Exception" in section[:400]


def test_deploying_production_needs_biometrics_everywhere():
    matrix = TrustMatrix()

    for context in Context:
        assert matrix.rule("deploy_production", "R1", context).effective_risk == "R3"


def test_the_camera_is_never_automatic():
    """§9's "NEVER AUTO" is a different thing from ASK: no amount of the model
    asking nicely makes it available."""
    matrix = TrustMatrix()

    ruling = matrix.rule("open_camera", "R1", Context.NIGHTOPS)

    assert ruling.authorisation is Authorisation.UNAVAILABLE
    assert ruling.effective_risk == "R3"


def test_an_unlisted_capability_keeps_its_own_risk():
    """A matrix that has to enumerate everything is wrong the first time
    somebody adds a tool, and wrong permissively."""
    ruling = TrustMatrix().rule("get_time", "R0", Context.OUTSIDE)

    assert ruling.authorisation is None
    assert ruling.effective_risk == "R0"
    assert ruling.raised is False


def test_restrictions_win_over_permissions():
    """A context can make something harder. It makes something easier only
    when the table says so and the base risk is not already above it."""
    matrix = TrustMatrix()

    ruling = matrix.rule("open_app", "R3", Context.OFFICE)

    assert ruling.authorisation is Authorisation.AUTO
    assert ruling.effective_risk == "R3"


def test_an_unknown_context_takes_the_strictest_cell_in_the_row():
    """Not knowing where you are is not a reason to act as though you are
    somewhere safe.

    This was the bug that made the whole matrix inert: nothing set the
    context, so it was permanently UNKNOWN, UNKNOWN had no rows, and every
    capability fell through to its base risk. A default that quietly means "no
    rule applies" is the most permissive possible reading of "I do not know
    where I am", which is exactly backwards."""
    matrix = TrustMatrix()

    unknown = matrix.rule("restart_dev_container", "R1", Context.UNKNOWN)
    office = matrix.rule("restart_dev_container", "R1", Context.OFFICE)

    assert unknown.authorisation is Authorisation.ASK   # the strictest cell
    assert unknown.effective_risk == "R2"
    assert office.effective_risk == "R1"


def test_every_row_covers_every_context():
    """A missing cell is a silent permission."""
    from friday_core.life.trust import MATRIX

    for name, row in MATRIX.items():
        for context in Context:
            assert context in row, f"{name} has no rule for {context.value}"


def test_an_unrecognised_risk_string_is_treated_as_the_highest():
    """A typo must not become a permission."""
    assert _rank("R9") > _rank("R3")


def test_raised_rulings_are_recorded():
    """"Why did it ask me that?" has to be answerable without reasoning about
    a table."""
    matrix = TrustMatrix()
    matrix.rule("restart_dev_container", "R1", Context.HOME)

    assert matrix.history[-1].capability == "restart_dev_container"
    assert matrix.as_dict()["recent_restrictions"]


def test_the_context_can_be_set_once_and_used():
    matrix = TrustMatrix()
    matrix.set_context(Context.OFFICE)

    assert matrix.rule("restart_dev_container", "R1").effective_risk == "R1"


# ══ P3.3.4 initiative budget ════════════════════════════════════════════════

def test_exceeding_a_budget_blocks_further_action():
    budget = InitiativeBudget([Limit(Resource.INTERRUPTION, 3)])

    allowed = [budget.spend(Resource.INTERRUPTION, f"report {i}")
               for i in range(5)]

    assert allowed == [True, True, True, False, False]


def test_the_refusal_records_why():
    """A silent block is indistinguishable from a broken feature, and someone
    will spend an afternoon debugging a notification that never arrives."""
    budget = InitiativeBudget([Limit(Resource.INTERRUPTION, 1)])
    budget.spend(Resource.INTERRUPTION, "first")

    budget.spend(Resource.INTERRUPTION, "mission report: run_tests")

    refusal = budget.refusals[-1]
    assert refusal.resource is Resource.INTERRUPTION
    assert "mission report: run_tests refused" in str(refusal)
    assert "1/1 interruption(s)" in str(refusal)


def test_grants_are_not_logged():
    """A log of everything that went fine is a log nobody reads."""
    budget = InitiativeBudget([Limit(Resource.INTERRUPTION, 5)])
    for _ in range(4):
        budget.spend(Resource.INTERRUPTION)

    assert budget.refusals == []


def test_the_window_is_rolling_not_calendar():
    """Six interruptions between 09:55 and 10:05 is six in ten minutes, and an
    hourly reset lets exactly that through twice."""
    now = time.time()
    budget = InitiativeBudget([Limit(Resource.INTERRUPTION, 2, window=3600)])
    budget.spend(Resource.INTERRUPTION, now=now - 3700)
    budget.spend(Resource.INTERRUPTION, now=now - 3650)

    assert budget.spend(Resource.INTERRUPTION, now=now) is True


def test_spending_can_be_checked_without_spending():
    budget = InitiativeBudget([Limit(Resource.INTERRUPTION, 1)])

    assert budget.may(Resource.INTERRUPTION) is True
    assert budget.may(Resource.INTERRUPTION) is True     # unchanged
    budget.spend(Resource.INTERRUPTION)
    assert budget.may(Resource.INTERRUPTION) is False


def test_an_unbudgeted_resource_is_unbounded():
    """A decision someone made by not adding a limit, not a loophole to close
    silently."""
    budget = InitiativeBudget([Limit(Resource.INTERRUPTION, 1)])

    assert all(budget.spend(Resource.NETWORK) for _ in range(100))


def test_the_defaults_are_mean_enough_to_bind():
    """A budget generous enough never to bind is one that has never been
    tested."""
    interruptions = next(l for l in DEFAULTS
                         if l.resource is Resource.INTERRUPTION)

    assert interruptions.allowance <= 10


def test_exhausted_budgets_are_observable():
    budget = InitiativeBudget([Limit(Resource.INTERRUPTION, 1)])
    budget.spend(Resource.INTERRUPTION)

    payload = budget.as_dict()

    assert payload["exhausted"] == ["interruption"]
    assert payload["limits"]["interruption"]["remaining"] == 0
    assert "out of budget" in payload["summary"]
    assert payload["recent_refusals"] == []


def test_a_healthy_budget_says_so():
    assert InitiativeBudget().describe() == "within budget."


# ── the wiring ──────────────────────────────────────────────────────────────

ASSISTANT_SRC = (ROOT / "backend" / "friday" / "assistant.py").read_text()


def test_mission_reports_spend_from_the_interruption_budget():
    """Reporting back is an interruption she CHOSE to make."""
    body = ASSISTANT_SRC[ASSISTANT_SRC.index("def _deliver_mission_reports"):]
    body = body[:body.index("\n    def ", 10)]

    assert "Resource.INTERRUPTION" in body
    assert "_budget.spend(" in body


def test_a_refused_report_is_skipped_not_lost():
    """The mission still finished and the report is still in the record — she
    just does not interrupt with it."""
    body = ASSISTANT_SRC[ASSISTANT_SRC.index("def _deliver_mission_reports"):]
    body = body[:body.index("\n    def ", 10)]

    assert "continue" in body
    assert "still finished" in body


def test_a_missing_budget_does_not_stop_the_report():
    body = ASSISTANT_SRC[ASSISTANT_SRC.index("def _deliver_mission_reports"):]
    body = body[:body.index("\n    def ", 10)]

    assert "_budget = None" in body


def test_the_budget_bounds_initiative_not_obedience():
    """Refusing a direct request because an internal counter is full is a
    system arguing with the person it works for. The only budgeted call sites
    are ones FRIDAY starts herself."""
    assert "budget" not in ASSISTANT_SRC[
        ASSISTANT_SRC.index("def handle_text"):
        ASSISTANT_SRC.index("def handle_text") + 3000]
