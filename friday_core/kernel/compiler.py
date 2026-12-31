"""friday_core/kernel/compiler.py

The Friday Intent Compiler.

Takes raw LLM tool-call output (a dict with {name, arguments}) and produces
a validated, typed ExecutionStep / ExecutionPlan.

Checks performed (in order):
1. Tool exists in the registry
2. Required arguments are present
3. No dependency cycles (for multi-step plans)
4. Risk level assigned from KernelRegistry
5. Device target assigned (pc / phone / any)
6. Background flag set for slow jobs
7. Timeout assigned from risk level

The compiler is stateless and synchronous — it does not call the LLM or
any tools. Validation failures raise CompilerError with a human-readable
message so the Brain can relay the error back to the user.
"""
from __future__ import annotations

import json
import uuid
from typing import Any

from jsonschema import Draft202012Validator
from pydantic import ValidationError

from friday_core.kernel.models import (
    CapabilitySnapshot,
    CompilationSnapshot,
    ExecutionPlan,
    ExecutionRetryPolicy,
    ExecutionStep,
    PolicySnapshot,
    RiskLevel,
    SourceChannel,
    TurnContext,
)
from friday_core.kernel.registry import KernelRegistry
from friday_core.kernel.schema_policy import (
    FORMAT_CHECKER,
    ArgumentSchemaPolicyError,
    normalize_argument_schema,
)


# ── Errors ────────────────────────────────────────────────────────────────────

class CompilerError(Exception):
    """Raised when a tool call cannot be compiled into a valid ExecutionStep."""
    pass


# ── Risk → default timeout ─────────────────────────────────────────────────────

_RISK_TIMEOUT: dict[str, int] = {
    "R0": 15,
    "R1": 30,
    "R2": 60,
    "R3": 120,
}


# ── Compiler ──────────────────────────────────────────────────────────────────

class IntentCompiler:
    """Compiles LLM tool calls into a validated ExecutionPlan.

    Usage:
        compiler = IntentCompiler(registry)
        step = compiler.compile_step({"name": "get_time", "arguments": {}})
        plan = compiler.compile_plan(calls, context)
    """

    def __init__(
        self,
        registry: KernelRegistry,
        *,
        policy_version: str = "1",
        confirm_r2: bool | None = None,
        auto_approve_r3: bool | None = None,
    ):
        self.registry = registry
        self._policy_version = policy_version
        self._confirm_r2 = confirm_r2
        self._auto_approve_r3 = auto_approve_r3

    def _effective_argument_schema(
        self,
        name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        """Return the exact schema used for this compilation."""
        try:
            schema = normalize_argument_schema(self.registry.argument_schema(name))
        except ArgumentSchemaPolicyError as exc:
            raise CompilerError(f"Tool '{name}' has an invalid registered argument schema: {exc}") from exc

        # confirmation_id is Kernel control metadata, not a provider argument.
        # Permit it through compilation even when a provider declares
        # additionalProperties=false; ToolRegistry consumes it before calling
        # the underlying implementation.
        if "confirmation_id" in arguments:
            properties = schema.setdefault("properties", {})
            if isinstance(properties, dict):
                properties.setdefault("confirmation_id", {"type": "string", "minLength": 1})
        return schema

    def _validate_arguments(self, name: str, arguments: dict[str, Any]) -> None:
        """Validate arguments against the provider's complete JSON Schema."""
        schema = self._effective_argument_schema(name, arguments)

        errors = sorted(
            Draft202012Validator(schema, format_checker=FORMAT_CHECKER).iter_errors(arguments),
            key=lambda error: tuple(str(part) for part in error.path),
        )
        if errors:
            error = errors[0]
            location = ".".join(str(part) for part in error.absolute_path)
            where = f" at '{location}'" if location else ""
            raise CompilerError(f"Tool '{name}' has invalid arguments{where}: {error.message}")

    # ── Single step ────────────────────────────────────────────────────────

    def compile_step(
        self,
        call: dict[str, Any],
        source: SourceChannel = "pc",
        step_id: str | None = None,
        depends_on: list[str] | None = None,
    ) -> ExecutionStep:
        """Compile one call while pinning a single registry generation."""
        with self.registry.schema_read_lock():
            return self._compile_step_locked(
                call,
                source=source,
                step_id=step_id,
                depends_on=depends_on,
            )

    def _compile_step_locked(
        self,
        call: dict[str, Any],
        source: SourceChannel = "pc",
        step_id: str | None = None,
        depends_on: list[str] | None = None,
    ) -> ExecutionStep:
        """Validate and compile one LLM tool call into an ExecutionStep.

        Args:
            call: dict with keys 'name' and 'arguments' (from LLM output).
            source: originating channel for device routing.
            step_id: optional explicit ID; auto-generated if None.
            depends_on: list of step IDs this step depends on.

        Returns:
            A fully validated ExecutionStep.

        Raises:
            CompilerError: if the tool call is invalid.
        """
        if not isinstance(call, dict):
            raise CompilerError("Tool call must be an object")

        name = call.get("name") or call.get("tool")
        if not isinstance(name, str) or not name.strip():
            raise CompilerError("Tool call is missing a 'name' field")
        name = name.strip()

        if "arguments" in call:
            arguments = call["arguments"]
        elif "args" in call:
            arguments = call["args"]
        else:
            arguments = {}
        if arguments is None:
            arguments = {}
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError as exc:
                raise CompilerError(f"Tool '{name}' arguments are not valid JSON: {exc.msg}") from exc
        if not isinstance(arguments, dict):
            raise CompilerError(f"Tool '{name}' arguments must be a JSON object")

        if step_id is not None and (not isinstance(step_id, str) or not step_id.strip()):
            raise CompilerError("Step ID must be a non-empty string")
        if depends_on is not None and (
            not isinstance(depends_on, list)
            or any(not isinstance(dep, str) or not dep.strip() for dep in depends_on)
        ):
            raise CompilerError("depends_on must be a list of non-empty step ID strings")

        # 1. Tool existence check
        if name not in self.registry.known_tools():
            raise CompilerError(
                f"Unknown tool: '{name}'. "
                f"Available tools: {sorted(self.registry.known_tools())[:10]}…"
            )

        # 2. Required argument check
        missing = [
            arg for arg in self.registry.required_args(name)
            if arg not in arguments
        ]
        if missing:
            raise CompilerError(
                f"Tool '{name}' is missing required arguments: {missing}"
            )
        self._validate_arguments(name, arguments)

        # 3. Risk level from registry
        risk_value = self.registry.get_risk_level(name)
        if risk_value not in ("R0", "R1", "R2", "R3"):
            raise CompilerError(f"Tool '{name}' has invalid risk level: {risk_value!r}")
        risk: RiskLevel = risk_value  # type: ignore[assignment]

        idempotency_key = call.get("idempotency_key")
        if idempotency_key is not None:
            if not isinstance(idempotency_key, str) or not idempotency_key.strip():
                raise CompilerError("idempotency_key must be a non-empty string")
            idempotency_key = idempotency_key.strip()
            if len(idempotency_key) > 128:
                raise CompilerError("idempotency_key must be at most 128 characters")

        raw_retry_policy = call.get("retry_policy")
        if raw_retry_policy is None:
            retry_policy = ExecutionRetryPolicy(max_attempts=2 if risk == "R0" else 1)
        else:
            try:
                retry_policy = ExecutionRetryPolicy.model_validate(raw_retry_policy)
            except ValidationError as exc:
                raise CompilerError(
                    f"Tool '{name}' has invalid retry_policy: {exc.errors()[0]['msg']}"
                ) from exc

        retry_safe = risk == "R0" or (
            risk == "R1" and self.registry.is_retry_safe(name)
        )
        if retry_policy.max_attempts > 1 and not retry_safe:
            raise CompilerError(
                f"Tool '{name}' is {risk} and is not registered as retry-safe"
            )
        if retry_policy.max_attempts > 1 and risk != "R0" and not idempotency_key:
            raise CompilerError(
                f"Retryable mutation '{name}' requires an idempotency_key"
            )

        # 4. Device target
        if self.registry.is_pc_only(name):
            device = "pc"
        elif self.registry.is_phone_only(name):
            device = "phone"
        else:
            device = "any"

        # 5. Phone cannot execute PC-only tools
        if source in ("phone", "phone_voice") and device == "pc":
            raise CompilerError(
                f"Tool '{name}' is a PC-only action and cannot be executed "
                f"from source '{source}'."
            )

        # 6. Background flag
        run_in_background = self.registry.is_background(name)

        # 7. Timeout from risk level
        timeout = _RISK_TIMEOUT.get(risk, 30)

        try:
            return ExecutionStep(
                id=(step_id.strip() if step_id else uuid.uuid4().hex[:12]),
                tool=name,
                arguments=arguments,
                depends_on=depends_on or [],
                risk=risk,
                timeout_seconds=timeout,
                idempotency_key=idempotency_key,
                retry_policy=retry_policy,
                retry_safe=retry_safe,
                device=device,
                run_in_background=run_in_background,
            )
        except ValidationError as exc:
            raise CompilerError(f"Tool '{name}' could not be compiled: {exc.errors()[0]['msg']}") from exc

    # ── Full plan ──────────────────────────────────────────────────────────

    def compile_plan(
        self,
        calls: list[dict[str, Any]],
        context: TurnContext,
        *,
        kernel_mode: str = "standalone",
        operating_mode: str = "UNKNOWN",
    ) -> ExecutionPlan:
        """Compile a plan against one stable registry schema generation."""
        with self.registry.schema_read_lock():
            return self._compile_plan_locked(
                calls,
                context,
                kernel_mode=kernel_mode,
                operating_mode=operating_mode,
            )

    def _compile_plan_locked(
        self,
        calls: list[dict[str, Any]],
        context: TurnContext,
        *,
        kernel_mode: str = "standalone",
        operating_mode: str = "UNKNOWN",
    ) -> ExecutionPlan:
        """Compile multiple LLM tool calls into a fully ordered ExecutionPlan.

        Each call in `calls` is compiled independently. Dependencies are not
        inferred automatically — the LLM must supply them explicitly via a
        'depends_on' list in each call dict.

        Args:
            calls: List of raw LLM tool-call dicts.
            context: Current turn context (source, conversation_id, etc.).

        Returns:
            A validated ExecutionPlan.

        Raises:
            CompilerError: if any step is invalid, or plan has cycles.
        """
        if not calls:
            raise CompilerError("Execution plan must contain at least one tool call")

        steps: list[ExecutionStep] = []
        for raw_call in calls:
            raw_step_id = None
            raw_depends_on = None
            if isinstance(raw_call, dict):
                raw_step_id = raw_call.get("id") or raw_call.get("step_id")
                raw_depends_on = raw_call.get("depends_on")
            step = self.compile_step(
                raw_call,
                source=context.source,
                step_id=raw_step_id,
                depends_on=raw_depends_on,
            )
            steps.append(step)

        capabilities: list[CapabilitySnapshot] = []
        for step in steps:
            capabilities.append(CapabilitySnapshot.from_schema(
                step_id=step.id,
                tool=step.tool,
                argument_schema=self._effective_argument_schema(step.tool, step.arguments),
                risk=step.risk,
                device=step.device,
                timeout_seconds=step.timeout_seconds,
                run_in_background=step.run_in_background,
                retry_safe=step.retry_safe,
            ))

        snapshot = CompilationSnapshot(
            tool_schema_hash=self.registry.schema_hash,
            policy=PolicySnapshot(
                version=self._policy_version,
                kernel_mode=kernel_mode,
                operating_mode=operating_mode,
                confirm_r2=self._confirm_r2,
                auto_approve_r3=self._auto_approve_r3,
            ),
            capabilities=tuple(capabilities),
        )

        try:
            plan = ExecutionPlan(
                conversation_id=context.conversation_id,
                source=context.source,
                response_mode=context.response_mode,
                steps=steps,
                user_text=context.user_text,
                compile_snapshot=snapshot,
            )
        except ValidationError as exc:
            raise CompilerError(f"Invalid execution plan: {exc.errors()[0]['msg']}") from exc

        # Validate dependency graph (raises if cyclic)
        try:
            plan.topo_sorted()
        except ValueError as e:
            raise CompilerError(str(e)) from e

        return plan
