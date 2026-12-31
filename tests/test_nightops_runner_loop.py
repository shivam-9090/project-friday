"""Tests for the NightOps mission execution loop.

This loop runs for hours with nobody watching, so the properties that matter
are the safety ones: it must not advance on the model's word alone, must not
execute a capability outside the session contract, must not spin forever on a
failing step, and must survive a worker dying mid-mission.
"""
from __future__ import annotations

import asyncio
import datetime
import sys
import uuid
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))
sys.path.append(str(ROOT_DIR / "backend"))

from friday_core.database import (  # noqa: E402
    Mission,
    MissionStep,
    NightSession,
    NotificationOutbox,
    StepAttempt,
    async_session_maker,
    init_db,
    run_db_sync,
)
from friday_core.kernel.nightops_runner import NightOpsRunner  # noqa: E402
from sqlalchemy import delete, select  # noqa: E402


# ── Fakes ──────────────────────────────────────────────────────────────────

class FakeAgent:
    """Stands in for NightAgent so tests never touch a live LLM."""

    def __init__(self, plan_steps=("do the thing",), verify=True, verify_reason="looks right",
                 execute_raises=None):
        self.plan_steps = plan_steps
        self.verify = verify
        self.verify_reason = verify_reason
        self.execute_raises = execute_raises
        self.tool_name = "read_files"
        self.tool_args = {}
        self.executed = []
        self.verified = []
        self.plan_calls = 0

    async def plan_mission(self, db, mission, policy):
        self.plan_calls += 1
        if not self.plan_steps:
            return False
        for i, summary in enumerate(self.plan_steps, start=1):
            db.add(MissionStep(
                mission_id=mission.id, step_number=i,
                summary=summary, input_context="ctx", status="pending",
            ))
        await db.commit()
        return True

    async def execute_step(self, db, mission, step, policy):
        if self.execute_raises:
            raise self.execute_raises
        if not policy.is_action_allowed(self.tool_name):
            return False, f"Capability '{self.tool_name}' is forbidden"
        if "path" in self.tool_args and not policy.is_path_safe(self.tool_args["path"]):
            return False, f"Path '{self.tool_args['path']}' outside allowed workspaces"
        step.tool_name = self.tool_name
        step.tool_args = self.tool_args
        await db.commit()
        self.executed.append(step.step_number)
        return True, "parsed"

    def verify_step(self, mission, step, tool_output):
        self.verified.append((step.step_number, tool_output))
        return self.verify, self.verify_reason

    def summarize_mission(self, mission, steps):
        return f"summary of {mission.title} ({len(steps)} steps)"


def make_runner(agent, tool_result="ok", tool_raises=None, max_attempts=4):
    calls = []

    def dispatch(name, args):
        calls.append((name, args))
        if tool_raises:
            raise tool_raises
        return tool_result

    runner = NightOpsRunner(agent=agent, execute_tool=dispatch, max_attempts=max_attempts)
    return runner, calls


# ── Fixture ────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def clean_db():
    async def _prep():
        await init_db()
        async with async_session_maker() as db:
            await db.execute(delete(StepAttempt))
            await db.execute(delete(MissionStep))
            await db.execute(delete(Mission))
            await db.execute(delete(NightSession))
            await db.execute(delete(NotificationOutbox))
            await db.commit()
    run_db_sync(_prep())
    yield


async def _seed(db, *, capabilities=None, workspaces=None, deadline=None,
                session_status="running", mission_status="ready"):
    ns = NightSession(
        id=uuid.uuid4(),
        name="test-night",
        status=session_status,
        allowed_workspaces=workspaces if workspaces is not None else [str(ROOT_DIR)],
        capabilities_contract=capabilities if capabilities is not None
        else {"allow": ["read_files", "run_tests", "write_files"]},
        budgets={"runtime_hours": 8},
        deadline=deadline,
    )
    db.add(ns)
    m = Mission(
        id=uuid.uuid4(),
        session_id=ns.id,
        title="test mission",
        type="research",
        status=mission_status,
        priority=1,
        objective="verify the loop works",
        acceptance_criteria=["it ran"],
    )
    db.add(m)
    await db.commit()
    return ns, m


# ── Tests ──────────────────────────────────────────────────────────────────

def test_tick_plans_then_executes_then_completes():
    """The end-to-end path that previously did not exist at all."""
    agent = FakeAgent(plan_steps=("step one",))
    runner, calls = make_runner(agent)

    async def scenario():
        async with async_session_maker() as db:
            _, mission = await _seed(db)
            mission_id = mission.id

        async with async_session_maker() as db:
            first = await runner.tick(db)
        assert first["action"] == "planned", first

        async with async_session_maker() as db:
            second = await runner.tick(db)
        assert second["action"] == "step_completed", second

        async with async_session_maker() as db:
            third = await runner.tick(db)
        assert third["action"] == "mission_completed", third

            # Mission is finished and the lease released.
        async with async_session_maker() as db:
            m = await db.get(Mission, mission_id)
            assert m.status == "completed"
            assert m.lease_owner is None

            outbox = (await db.execute(select(NotificationOutbox))).scalars().all()
            assert any("complete" in o.title.lower() for o in outbox)

    run_db_sync(scenario())
    assert calls, "the tool was never actually dispatched"


def test_idle_when_there_is_nothing_to_do():
    agent = FakeAgent()
    runner, _ = make_runner(agent)

    async def scenario():
        async with async_session_maker() as db:
            return await runner.tick(db)

    assert run_db_sync(scenario())["action"] == "idle"


def test_failed_verification_does_not_advance_the_step():
    """The critic is the whole safety story: 'the model said done' is not done."""
    agent = FakeAgent(plan_steps=("step one",), verify=False, verify_reason="output was an error")
    runner, _ = make_runner(agent)

    async def scenario():
        async with async_session_maker() as db:
            await _seed(db)
        async with async_session_maker() as db:
            await runner.tick(db)          # plan
        async with async_session_maker() as db:
            result = await runner.tick(db)  # execute -> verification fails
        assert result["action"] == "step_retry", result

        async with async_session_maker() as db:
            steps = (await db.execute(select(MissionStep))).scalars().all()
            assert steps[0].status == "pending", "a failed step must not be marked completed"

    run_db_sync(scenario())


def test_repeated_failure_blocks_the_mission_instead_of_looping_forever():
    agent = FakeAgent(plan_steps=("step one",), verify=False)
    runner, _ = make_runner(agent, max_attempts=3)

    async def scenario():
        async with async_session_maker() as db:
            _, mission = await _seed(db)
            mission_id = mission.id

        actions = []
        for _ in range(6):
            async with async_session_maker() as db:
                actions.append((await runner.tick(db))["action"])

        assert "mission_blocked" in actions, actions

        async with async_session_maker() as db:
            m = await db.get(Mission, mission_id)
            assert m.status == "blocked"
            outbox = (await db.execute(select(NotificationOutbox))).scalars().all()
            assert any("blocked" in o.title.lower() for o in outbox)

    run_db_sync(scenario())


def test_capability_outside_the_contract_is_refused():
    """Deterministic policy, not model judgement, gates what may run."""
    agent = FakeAgent(plan_steps=("push the branch",))
    agent.tool_name = "github_push"          # never allowed, per NightOpsPolicy
    runner, calls = make_runner(agent)

    async def scenario():
        async with async_session_maker() as db:
            await _seed(db, capabilities={"allow": ["read_files", "github_push"]})
        async with async_session_maker() as db:
            await runner.tick(db)           # plan
        async with async_session_maker() as db:
            result = await runner.tick(db)  # attempt -> refused
        assert result["action"] == "step_retry"
        assert "forbidden" in result["detail"].lower(), result

    run_db_sync(scenario())
    assert calls == [], "a forbidden capability must never reach the dispatcher"


def test_write_outside_allowed_workspace_is_refused():
    agent = FakeAgent(plan_steps=("write a file",))
    agent.tool_name = "write_files"
    agent.tool_args = {"path": "/etc/passwd"}
    runner, calls = make_runner(agent)

    async def scenario():
        async with async_session_maker() as db:
            await _seed(db, workspaces=[str(ROOT_DIR)])
        async with async_session_maker() as db:
            await runner.tick(db)
        async with async_session_maker() as db:
            result = await runner.tick(db)
        assert result["action"] == "step_retry"
        assert "outside" in result["detail"].lower(), result

    run_db_sync(scenario())
    assert calls == [], "a path outside the workspace must never reach the dispatcher"


def test_a_raising_tool_is_recorded_not_propagated():
    agent = FakeAgent(plan_steps=("step one",))
    runner, _ = make_runner(agent, tool_raises=RuntimeError("disk full"))

    async def scenario():
        async with async_session_maker() as db:
            await _seed(db)
        async with async_session_maker() as db:
            await runner.tick(db)
        async with async_session_maker() as db:
            result = await runner.tick(db)
        assert result["action"] == "step_retry"
        assert "disk full" in result["detail"]

        async with async_session_maker() as db:
            attempts = (await db.execute(select(StepAttempt))).scalars().all()
            assert any(a.classification == "tool_error" for a in attempts)

    run_db_sync(scenario())


def test_a_raising_agent_execute_step_is_recorded_not_propagated():
    """execute_step() (the agent/LLM side picking the tool) used to have no
    try/except at all — unlike _dispatch() (the tool side) right below it,
    which already retries through _record_failure. An agent-side hiccup (a
    timeout talking to Ollama, a JSON parse error) is at least as likely as a
    tool error, but it used to skip the whole retry budget and fail the
    mission outright on the very first occurrence. Must behave exactly like
    test_a_raising_tool_is_recorded_not_propagated above."""
    agent = FakeAgent(plan_steps=("step one",), execute_raises=RuntimeError("ollama timed out"))
    runner, calls = make_runner(agent)

    async def scenario():
        async with async_session_maker() as db:
            await _seed(db)
        async with async_session_maker() as db:
            await runner.tick(db)           # plan
        async with async_session_maker() as db:
            result = await runner.tick(db)  # execute -> agent raises
        assert result["action"] == "step_retry", result
        assert "ollama timed out" in result["detail"]

        async with async_session_maker() as db:
            steps = (await db.execute(select(MissionStep))).scalars().all()
            assert steps[0].status == "pending", "a retryable failure must not be marked completed/failed"

            attempts = (await db.execute(select(StepAttempt))).scalars().all()
            assert any(a.classification == "agent_error" for a in attempts)

            m = (await db.execute(select(Mission))).scalars().all()[0]
            assert m.status == "running", "must still be retryable, not blocked on the first hiccup"

    run_db_sync(scenario())
    assert calls == [], "the tool must never be dispatched if the agent raised before returning ok=True"


def test_paused_session_returns_the_mission_to_the_pool():
    agent = FakeAgent()
    runner, calls = make_runner(agent)

    async def scenario():
        async with async_session_maker() as db:
            _, mission = await _seed(db, session_status="paused")
            mission_id = mission.id
        async with async_session_maker() as db:
            result = await runner.tick(db)
        assert result["action"] == "session_inactive"

        async with async_session_maker() as db:
            m = await db.get(Mission, mission_id)
            assert m.status == "ready"
            assert m.lease_owner is None

    run_db_sync(scenario())
    assert calls == [], "a paused session must not execute anything"


def test_deadline_stops_the_session_and_blocks_unfinished_missions():
    agent = FakeAgent()
    runner, _ = make_runner(agent)

    async def scenario():
        past = datetime.datetime.utcnow() - datetime.timedelta(minutes=5)
        async with async_session_maker() as db:
            ns, mission = await _seed(db, deadline=past)
            ns_id, mission_id = ns.id, mission.id

        async with async_session_maker() as db:
            await runner.tick(db)

        async with async_session_maker() as db:
            assert (await db.get(NightSession, ns_id)).status == "completed"
            assert (await db.get(Mission, mission_id)).status == "blocked"

    run_db_sync(scenario())


def test_worker_crash_mid_mission_is_reclaimed():
    """A killed worker leaves an expired lease; the next tick must recover it."""
    agent = FakeAgent(plan_steps=("step one",))
    runner, _ = make_runner(agent)

    async def scenario():
        async with async_session_maker() as db:
            _, mission = await _seed(db)
            mission_id = mission.id
            # Simulate a dead worker still nominally holding the mission.
            m = await db.get(Mission, mission_id)
            m.status = "running"
            m.lease_owner = "dead-worker-1"
            m.lease_expires_at = datetime.datetime.utcnow() - datetime.timedelta(minutes=10)
            await db.commit()

        async with async_session_maker() as db:
            result = await runner.tick(db)

        assert result["reclaimed"] >= 1, result
        async with async_session_maker() as db:
            m = await db.get(Mission, mission_id)
            assert m.lease_owner != "dead-worker-1"

    run_db_sync(scenario())


def test_unplannable_mission_fails_cleanly():
    agent = FakeAgent(plan_steps=())   # planner returns nothing usable
    runner, _ = make_runner(agent)

    async def scenario():
        async with async_session_maker() as db:
            _, mission = await _seed(db)
            mission_id = mission.id
        async with async_session_maker() as db:
            result = await runner.tick(db)
        assert result["action"] == "plan_failed"
        async with async_session_maker() as db:
            assert (await db.get(Mission, mission_id)).status == "failed"

    run_db_sync(scenario())


def test_worker_registers_the_nightops_tick():
    """Guard the wiring — the loop existing but never being scheduled was the bug."""
    from apps.worker.main import WorkerSettings, nightops_tick

    assert nightops_tick in WorkerSettings.functions
    cron_funcs = [getattr(c, "coroutine", None) for c in WorkerSettings.cron_jobs]
    assert nightops_tick in cron_funcs, "nightops_tick is not scheduled by any cron job"
