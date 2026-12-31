from __future__ import annotations

import json
import re
import requests
import uuid
import datetime
from pathlib import Path
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update
from sqlalchemy.orm import selectinload

from friday_core.config import settings
from friday_core.database import (
    async_session_maker,
    NightSession,
    Mission,
    MissionStep,
    StepAttempt,
    MissionArtifact,
)
from friday_core.security import NightOpsPolicy


def _extract_json(s: str) -> dict | None:
    s = (s or "").strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", s, re.S)
    if m:
        s = m.group(1).strip()
    i = s.find("{")
    if i < 0:
        return None
    depth = 0
    instr = esc = False
    for j in range(i, len(s)):
        c = s[j]
        if esc:
            esc = False
            continue
        if c == "\\":
            esc = True
            continue
        if c == '"':
            instr = not instr
        elif not instr:
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(s[i:j + 1])
                    except Exception:
                        return None
    return None


class NightAgent:
    """Orchestrates Planner, Executor, Critic, and Recovery Planner roles for NightOps missions."""

    def __init__(self, host: str = "http://localhost:11434", model: str = "gpt-oss:20b"):
        self.host = host.rstrip("/")
        self.model = model
        # Must stay equal to llm.num_ctx in config.yaml. ollama keys a loaded
        # model on its context size, so any component talking to the SAME model
        # with a different num_ctx evicts and reloads it (~3.8s each way here),
        # and the cost lands on whatever the user does next.
        self.num_ctx = 16384

    def _llm(self, system: str, user: str) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user}
            ],
            "options": {"temperature": 0.2, "num_ctx": self.num_ctx}
        }
        try:
            r = requests.post(f"{self.host}/api/chat", json=payload, timeout=300)
            r.raise_for_status()
            return (r.json()["message"].get("content") or "").strip()
        except Exception as e:
            return f"Error communicating with LLM: {e}"

    def build_compact_timeline(self, steps: list[MissionStep]) -> str:
        """Compresses long session history into a compact Markdown timeline."""
        lines = []
        for s in sorted(steps, key=lambda x: x.step_number):
            status_symbol = "✓" if s.status == "completed" else "✗" if s.status == "failed" else "⏳"
            lines.append(f"- Step {s.step_number} [{status_symbol}]: {s.summary or 'No description'}")
            if s.evidence:
                lines.append(f"  Evidence: {json.dumps(s.evidence)}")
        return "\n".join(lines)

    async def plan_mission(
        self,
        db: AsyncSession,
        mission: Mission,
        policy: NightOpsPolicy
    ) -> bool:
        """Invokes the Planner model to create step-by-step mission checkpoints."""
        system_prompt = (
            "you are the FRIDAY NightOps PLANNER. given a mission objective, produce a step-by-step plan. "
            "each step represents a single, verifiable goal. return STRICT JSON ONLY "
            "with shape: {\"steps\": [{\"number\": int, \"summary\": str, \"input_context\": str}]}. "
            "do not include code blocks or markdown text outside the JSON."
        )
        user_prompt = (
            f"objective: {mission.objective}\n"
            f"acceptance_criteria: {json.dumps(mission.acceptance_criteria)}\n"
            f"allowed_workspaces: {json.dumps(policy.allowed_workspaces)}\n"
        )

        reply = self._llm(system_prompt, user_prompt)
        plan_data = _extract_json(reply)
        if not plan_data or "steps" not in plan_data:
            return False

        for s_data in plan_data["steps"]:
            step = MissionStep(
                mission_id=mission.id,
                step_number=s_data["number"],
                summary=s_data["summary"],
                input_context=s_data["input_context"],
                status="pending"
            )
            db.add(step)

        await db.commit()
        return True

    async def execute_step(
        self,
        db: AsyncSession,
        mission: Mission,
        step: MissionStep,
        policy: NightOpsPolicy
    ) -> tuple[bool, str]:
        """Invokes Executor role to produce the tool call args, executes policy checker, and records execution attempt."""
        # 1. Classify executor prompt
        system_prompt = (
            "you are the FRIDAY NightOps EXECUTOR. given a specific step summary, input context, "
            "and previous attempts timeline, choose the next tool and arguments to run. "
            "you can use standard registered tools like: 'read_file', 'write_file', 'run_command', 'search_web'. "
            "return STRICT JSON ONLY with shape: {\"tool_name\": str, \"arguments\": dict}. "
            "do not include code blocks or markdown text outside the JSON."
        )

        stmt = select(MissionStep).where(MissionStep.mission_id == mission.id).options(selectinload(MissionStep.attempts))
        res = await db.execute(stmt)
        all_steps = res.scalars().all()
        timeline = self.build_compact_timeline(all_steps)

        user_prompt = (
            f"mission objective: {mission.objective}\n"
            f"step summary: {step.summary}\n"
            f"step input context: {step.input_context}\n"
            f"previous steps history:\n{timeline}\n"
        )

        reply = self._llm(system_prompt, user_prompt)
        tool_data = _extract_json(reply)
        if not tool_data or "tool_name" not in tool_data:
            return False, "Failed to parse tool call from LLM output"

        tool_name = tool_data["tool_name"]
        args = tool_data.get("arguments", {})

        # 2. Safety policy contract check
        if not policy.is_action_allowed(tool_name):
            return False, f"Capability '{tool_name}' is forbidden under the current NightOps security contract"

        # Check target workspace path if file write/edit tool
        if "path" in args and not policy.is_path_safe(args["path"]):
            return False, f"Path '{args['path']}' resides outside the allowed session workspaces"

        # Store step execution intent
        step.tool_name = tool_name
        step.tool_args = args
        await db.commit()

        # Return success with parsed action info
        return True, f"Parsed tool call: {tool_name} with args {args}"

    def verify_step(
        self,
        mission: Mission,
        step: MissionStep,
        tool_output: str,
    ) -> tuple[bool, str]:
        """Critic role: decide from EVIDENCE whether a step actually succeeded.

        NightOps must not advance just because the executor model said "done" —
        the whole point of running unattended is that nobody is watching. This
        judges the tool's real output against the step's goal.

        Returns (passed, reason).
        """
        system_prompt = (
            "you are the FRIDAY NightOps CRITIC. you are given a step goal and the RAW "
            "output produced by running a tool. decide whether the step's goal was "
            "genuinely achieved by that output. be strict: an error message, an empty "
            "result, a stack trace, a non-zero exit code or output unrelated to the goal "
            "is a FAILURE. return STRICT JSON ONLY with shape: "
            "{\"passed\": bool, \"reason\": str}. no markdown, no code fences."
        )
        user_prompt = (
            f"mission objective: {mission.objective}\n"
            f"acceptance criteria: {json.dumps(mission.acceptance_criteria)}\n"
            f"step goal: {step.summary}\n"
            f"tool executed: {step.tool_name}\n"
            f"tool arguments: {json.dumps(step.tool_args or {})}\n"
            f"raw tool output:\n{(tool_output or '')[:4000]}\n"
        )

        reply = self._llm(system_prompt, user_prompt)
        verdict = _extract_json(reply)
        if not verdict or "passed" not in verdict:
            # An unparseable verdict is not a pass. Failing closed is the whole
            # reason the critic exists.
            return False, "critic returned an unparseable verdict"
        return bool(verdict["passed"]), str(verdict.get("reason", ""))

    def summarize_mission(self, mission: Mission, steps: list[MissionStep]) -> str:
        """Write the human-facing morning summary for one finished mission."""
        timeline = self.build_compact_timeline(steps)
        system_prompt = (
            "you are the FRIDAY NightOps REPORTER. summarize what happened overnight "
            "for the user to read with coffee. be concise and factual: what was "
            "attempted, what actually landed, what is blocked and what needs a human. "
            "plain prose, at most 8 lines. no markdown headers."
        )
        user_prompt = (
            f"mission: {mission.title}\n"
            f"objective: {mission.objective}\n"
            f"final status: {mission.status}\n"
            f"timeline:\n{timeline}\n"
        )
        out = self._llm(system_prompt, user_prompt)
        if out.startswith("Error communicating with LLM"):
            # Never let a dead model erase the record — fall back to the facts.
            return f"{mission.title}: {mission.status}.\n{timeline}"
        return out
