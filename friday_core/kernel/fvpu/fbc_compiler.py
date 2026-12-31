"""friday_core/kernel/fvpu/fbc_compiler.py

FBC Compiler — converts a validated ExecutionPlan into an FBCProgram.

This is the bridge between the Intent Compiler (which produces typed Pydantic
plans) and the FVPU (which executes bytecode programs).

Compilation steps:
1. Walk ExecutionPlan.topo_sorted() to get dependency-ordered steps
2. Group steps that can run in parallel (same dependency depth, no mutual deps)
3. Emit LOAD instructions for plan-level inputs
4. For each parallel group: emit PARALLEL block; for singles: emit CALL
5. For R2/R3 steps: emit APPROVE instruction before the CALL
6. Emit EMIT instructions for key state transitions
7. Emit RETURN with a summary result string
8. Sign the program and set tool_schema_hash + policy_version

The compiler is deterministic: same plan → same bytecode (modulo timestamps).
"""
from __future__ import annotations

import threading

from friday_core.kernel.fvpu.opcodes import Opcode, FBCInstruction
from friday_core.kernel.fvpu.program import FBCProgram
from friday_core.kernel.models import (
    CapabilitySnapshot,
    CompilationSnapshot,
    PolicySnapshot,
)
from friday_core.kernel.registry import hash_tool_schemas


# ── Compiler ──────────────────────────────────────────────────────────────────

class FBCCompiler:
    """Compiles an ExecutionPlan into a signed FBCProgram.

    Usage:
        compiler = FBCCompiler(tool_schemas)
        program = compiler.compile(plan, name="start_work_mode")
    """

    def __init__(
        self,
        tool_schemas: list[dict] | None = None,
        policy_version: str = "1",
        fbc_secret: str = "",
    ):
        """
        Args:
            tool_schemas: List of OpenAI-style tool schema dicts. Used to compute
                          tool_schema_hash for cache invalidation.
            policy_version: Current policy engine version string.
            fbc_secret: HMAC secret for signing .fbc programs.
        """
        self._schemas = tool_schemas or []
        self._policy_version = policy_version
        self._secret = fbc_secret
        self._schema_hash = self._hash_schemas(self._schemas)
        self._state_lock = threading.RLock()

    # ── Public API ────────────────────────────────────────────────────────

    def compile(
        self,
        plan,
        name: str = "",
        version: int = 1,
    ) -> FBCProgram:
        """Compile while pinning one schema/policy generation."""
        with self._state_lock:
            return self._compile_locked(plan, name=name, version=version)

    def _compile_locked(
        self,
        plan,              # ExecutionPlan
        name: str = "",
        version: int = 1,
    ) -> FBCProgram:
        """Compile an ExecutionPlan into a signed FBCProgram.

        Args:
            plan: A validated friday_core.kernel.models.ExecutionPlan.
            name: Workflow name for FastPath lookup. Defaults to plan intent.
            version: Program version number.

        Returns:
            A signed FBCProgram ready for the verifier and interpreter.
        """
        if (
            plan.compile_snapshot is not None
            and not plan.compile_snapshot.is_compatible_with(
                tool_schema_hash=self._schema_hash,
                policy_version=self._policy_version,
            )
        ):
            raise ValueError(
                "ExecutionPlan compile snapshot is incompatible with the current "
                "tool schemas or policy version"
            )

        self._validate_execution_policies(plan)

        prog_name = name or plan.user_text or "unnamed_workflow"
        prog = FBCProgram(
            name=prog_name,
            version=version,
            policy_version=self._policy_version,
            tool_schema_hash=self._schema_hash,
            compile_snapshot=self._compile_snapshot(plan),
        )

        # 1. Load source context
        prog.add(FBCInstruction(
            op=Opcode.EMIT,
            kwargs={"event": "plan.compiled", "payload": {"program": prog_name}},
        ))

        # 2. Load declared inputs from plan
        if plan.user_text:
            prog.add(FBCInstruction(
                op=Opcode.LOAD,
                args=["user_text", plan.user_text],
            ))

        # 3. Sort steps topologically and group parallel batches
        # Never compile an invalid dependency graph. Sequential fallback would
        # silently erase dependency semantics and could execute work in an
        # order the validated plan never authorized.
        ordered_steps = plan.topo_sorted()

        parallel_groups = self._group_parallel(ordered_steps)

        # 4. Emit instructions for each group
        for group in parallel_groups:
            if len(group) == 1:
                self._emit_single_step(prog, group[0])
            else:
                self._emit_parallel_group(prog, group)

        # 5. Final RETURN with summary
        n_tools = len(plan.steps)
        prog.add(FBCInstruction(
            op=Opcode.RETURN,
            args=[f"Completed {n_tools} step(s) from '{prog_name}'."],
        ))

        # 6. Sign
        prog.sign(self._secret)
        return prog

    def _validate_execution_policies(self, plan) -> None:
        """Prevent trusted compilation from signing unsafe mutation retries."""
        retry_safe_tools = {
            schema.get("function", {}).get("name")
            for schema in self._schemas
            if (
                schema.get("x-friday-retry-safe") is True
                or schema.get("function", {}).get("x-friday-retry-safe") is True
            )
        }
        for step in plan.steps:
            if step.retry_policy.max_attempts <= 1 or step.risk == "R0":
                continue
            if (
                step.risk == "R1"
                and step.retry_safe
                and step.tool in retry_safe_tools
                and step.idempotency_key
            ):
                continue
            raise ValueError(
                f"ExecutionStep '{step.id}' cannot automatically retry {step.risk} "
                f"tool '{step.tool}'"
            )

    # ── Step emission ─────────────────────────────────────────────────────

    def _emit_single_step(self, prog: FBCProgram, step) -> None:
        """Emit instructions for one ExecutionStep."""
        # R2/R3 require APPROVE gate before the CALL
        if step.risk in ("R2", "R3"):
            prog.add(FBCInstruction(
                op=Opcode.APPROVE,
                risk=step.risk,
                kwargs={"tool": step.tool, "risk": step.risk},
                step_id=step.id,
            ))

        # The CALL instruction
        result_reg = f"result_{step.id}"
        prog.add(FBCInstruction(
            op=Opcode.CALL,
            args=[step.tool],
            kwargs=self._call_kwargs(step, result_reg),
            step_id=step.id,
            timeout=step.timeout_seconds,
            risk=step.risk,
        ))

    def _emit_parallel_group(self, prog: FBCProgram, group: list) -> None:
        """Emit a PARALLEL block for steps that can run concurrently."""
        # Check if any in the group is R2/R3 — if so, gate the whole group
        max_risk = max((s.risk for s in group), key=lambda r: ["R0", "R1", "R2", "R3"].index(r))
        if max_risk in ("R2", "R3"):
            prog.add(FBCInstruction(
                op=Opcode.APPROVE,
                risk=max_risk,
                kwargs={
                    "tool": f"parallel({','.join(s.tool for s in group)})",
                    "risk": max_risk,
                },
            ))

        sub_instructions = []
        for step in group:
            sub_instructions.append({
                "op": Opcode.CALL.value,
                "args": [step.tool],
                "kwargs": self._call_kwargs(step, f"result_{step.id}"),
                "step_id": step.id,
                "timeout": step.timeout_seconds,
                "risk": step.risk,
            })

        prog.add(FBCInstruction(
            op=Opcode.PARALLEL,
            kwargs={
                "instructions": sub_instructions,
                "into": "parallel_result",
            },
            risk=max_risk,
        ))

    @staticmethod
    def _call_kwargs(step, result_register: str) -> dict:
        """Encode execution controls beside the CALL they govern."""
        kwargs = {
            "tool": step.tool,
            "args": step.arguments,
            "into": result_register,
            "retry_policy": step.retry_policy.model_dump(mode="json"),
            "retry_safe": step.retry_safe,
        }
        if step.idempotency_key is not None:
            kwargs["idempotency_key"] = step.idempotency_key
        return kwargs

    # ── Parallelism detection ─────────────────────────────────────────────

    @staticmethod
    def _group_parallel(steps: list) -> list[list]:
        """Group steps into batches that can safely run in parallel.

        A group is a set of steps where no step depends on any other step in
        the same group. We use a simple depth-based grouping:
        - Assign each step a depth = max(dep depths) + 1
        - Steps at the same depth with no intra-group deps can run in parallel
        """
        if not steps:
            return []

        step_by_id = {s.id: s for s in steps}
        depth: dict[str, int] = {}

        def get_depth(step_id: str) -> int:
            if step_id in depth:
                return depth[step_id]
            s = step_by_id.get(step_id)
            if not s or not s.depends_on:
                depth[step_id] = 0
                return 0
            d = max(get_depth(dep) for dep in s.depends_on) + 1
            depth[step_id] = d
            return d

        for step in steps:
            get_depth(step.id)

        # Group by depth
        from collections import defaultdict
        by_depth: dict[int, list] = defaultdict(list)
        for step in steps:
            by_depth[depth[step.id]].append(step)

        return [by_depth[d] for d in sorted(by_depth)]

    # ── Schema hash ───────────────────────────────────────────────────────

    def _compile_snapshot(self, plan) -> dict:
        """Return plan evidence, synthesising it for legacy/manual plans."""
        if plan.compile_snapshot is not None:
            return plan.compile_snapshot.model_dump(mode="json")

        schemas_by_name = {
            schema.get("function", {}).get("name"): schema
            for schema in self._schemas
        }
        capabilities = []
        for step in plan.steps:
            full_schema = schemas_by_name.get(step.tool, {})
            argument_schema = full_schema.get("function", {}).get(
                "parameters", {"type": "object", "properties": {}}
            )
            capabilities.append(CapabilitySnapshot.from_schema(
                step_id=step.id,
                tool=step.tool,
                argument_schema=argument_schema,
                risk=step.risk,
                device=step.device,
                timeout_seconds=step.timeout_seconds,
                run_in_background=step.run_in_background,
                retry_safe=step.retry_safe,
            ))

        snapshot = CompilationSnapshot(
            tool_schema_hash=self._schema_hash,
            policy=PolicySnapshot(
                version=self._policy_version,
                kernel_mode="unknown",
                operating_mode="UNKNOWN",
            ),
            capabilities=tuple(capabilities),
        )
        return snapshot.model_dump(mode="json")

    @staticmethod
    def _hash_schemas(schemas: list[dict]) -> str:
        return hash_tool_schemas(schemas)

    @property
    def schema_hash(self) -> str:
        with self._state_lock:
            return self._schema_hash

    @property
    def policy_version(self) -> str:
        with self._state_lock:
            return self._policy_version

    def update_tool_schemas(self, schemas: list[dict]) -> None:
        """Refresh the schema fingerprint after dynamic tool reconnection."""
        with self._state_lock:
            self._schemas = list(schemas)
            self._schema_hash = self._hash_schemas(self._schemas)
