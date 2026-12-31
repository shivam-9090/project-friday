"""friday_core/kernel/runtime.py

ExecutionKernel — the main Friday Cognitive Runtime entry point.

This class is the single boundary between Brain.respond() and actual
tool execution. It replaces the direct call:
    result = self.tools.call(name, args)
with:
    result = self.kernel.execute_tool_sync(tool=name, arguments=args, context=ctx)

The kernel operates in one of two modes, controlled by the
FRIDAY_KERNEL_MODE environment variable:

    shadow  (default)
        - Legacy tools.call() runs and produces the real result
        - Kernel runs compiler + policy in parallel and logs any divergence
        - Zero behaviour change for users during rollout

    enforce
        - Kernel is the sole execution path
        - Policy violations block execution
        - All steps are recorded to DB

FastPath / FVPU features are controlled by the FRIDAY_FVPU_MODE env var:
    off     — disable FastPath matching and FVPU interpreter
    shadow  — match and run FVPU in parallel, legacy/LLM path is authoritative
    enforce — execute matched commands directly on FVPU, bypassing LLM
"""
from __future__ import annotations

import datetime
import logging
import os
import threading
import uuid
from typing import Any

from friday_core.kernel.adapters.legacy_tools import LegacyToolAdapter
from friday_core.kernel.adapters.background_jobs import BackgroundJobAdapter
from friday_core.kernel.compiler import IntentCompiler, CompilerError
from friday_core.kernel.executor import StepExecutor, StepPermanentExecutionError
from friday_core.kernel.models import ExecutionPlan, ExecutionStep, TurnContext
from friday_core.kernel.policy import PolicyEngine, PolicyDecision
from friday_core.kernel.registry import KernelRegistry
from friday_core.kernel.scheduler import PriorityScheduler

# FastPath / FVPU Imports
from friday_core.kernel.modes import ModeManager, OperatingMode
from friday_core.kernel.fvpu.fbc_compiler import FBCCompiler
from friday_core.kernel.fvpu.verifier import FBCVerifier, VerifierError
from friday_core.kernel.fvpu.context import FVPUContext
from friday_core.kernel.fvpu.interpreter import FVPUInterpreter, FVPUCancelled, FVPUError
from friday_core.kernel.fastpath.matcher import FastPathMatcher
from friday_core.kernel.fastpath.cache import FastPathCache
from friday_core.kernel.fastpath.promoter import FastPathPromoter
from friday_core.turn import TurnOutput, ToolEvent

logger = logging.getLogger("friday.kernel")


class ExecutionKernel:
    """The Friday Cognitive Runtime kernel.

    Instantiate once per Orchestrator. Inject into Brain at init time.

    Args:
        tools: The existing ToolRegistry instance.
        cfg: Friday config object (for policy settings).
        event_bus: Optional EventBus for realtime event publishing.
        redis_pool: Optional arq Redis pool for background jobs.
    """

    def __init__(
        self,
        tools: Any,                 # ToolRegistry
        cfg: Any = None,
        event_bus: Any = None,
        redis_pool: Any = None,
    ):
        self._mode = os.getenv("FRIDAY_KERNEL_MODE", "shadow").strip().lower()
        if self._mode not in ("shadow", "enforce"):
            logger.warning(f"Unknown FRIDAY_KERNEL_MODE='{self._mode}', defaulting to 'shadow'")
            self._mode = "shadow"

        self._fvpu_mode = os.getenv("FRIDAY_FVPU_MODE", "enforce").strip().lower()
        if self._fvpu_mode not in ("off", "shadow", "enforce"):
            logger.warning(f"Unknown FRIDAY_FVPU_MODE='{self._fvpu_mode}', defaulting to 'enforce'")
            self._fvpu_mode = "enforce"

        logger.info(f"[kernel] Starting in mode: {self._mode.upper()} (FVPU: {self._fvpu_mode.upper()})")

        # Build internal components
        self._schema_state_lock = threading.RLock()
        self._adapter = LegacyToolAdapter(tools)
        # Expose adapter schemas so Brain can build its tool prompt unchanged
        self.schemas = self._adapter.schemas

        self._policy = PolicyEngine(cfg)
        policy_config = self._policy.snapshot_config()
        self._registry = KernelRegistry(tools)
        self._compiler = IntentCompiler(
            self._registry,
            policy_version=str(policy_config["version"]),
            confirm_r2=bool(policy_config["confirm_r2"]),
            auto_approve_r3=bool(policy_config["auto_approve_r3"]),
        )
        self._bg_adapter = BackgroundJobAdapter(redis_pool)
        self._scheduler = PriorityScheduler(self._bg_adapter)
        self._event_bus = event_bus
        self._cfg = cfg
        self._redis_pool = redis_pool

        # Operating Mode Manager (LOCAL, AWAY, LOCKED, EMERGENCY)
        self.modes = ModeManager(redis_pool)

        # FBC / FVPU compilation and execution components
        self._fbc_compiler = FBCCompiler(
            tool_schemas=self.schemas(),
            policy_version=str(policy_config["version"]),
            fbc_secret=os.getenv("FRIDAY_FBC_SECRET", "friday-fbc-dev")
        )
        self._fastpath_matcher = FastPathMatcher()
        
        local_workflows_dir = os.path.join(os.path.expanduser(os.environ.get("FRIDAY_HOME", "~/.friday")), "workflows")
        self._fastpath_cache = FastPathCache(
            local_dir=local_workflows_dir,
            redis_pool=redis_pool,
            secret=os.getenv("FRIDAY_FBC_SECRET", "friday-fbc-dev"),
            expected_schema_hash=self._fbc_compiler.schema_hash,
            expected_policy_version=self._fbc_compiler.policy_version,
        )
        self._fastpath_promoter = FastPathPromoter(
            cache=self._fastpath_cache,
            matcher=self._fastpath_matcher,
            compiler=self._fbc_compiler
        )
        self._verifier = FBCVerifier(
            known_tools=self._registry.known_tools()
        )

        # Load existing FastPath workflows from disk on startup
        self._load_fastpath_patterns()

        # Inject kernel reference into tools for cancellation registration
        tools.kernel = self
        if hasattr(tools, "add_schema_change_callback"):
            tools.add_schema_change_callback(self.invalidate_schema_cache)
            # Close the registration race: a dynamic tool generation may have
            # landed after component construction but before callback hookup.
            self.invalidate_schema_cache()

        # Process cancellation registry
        self._cancellations: dict[str, set[Any]] = {}

        # Local Software Fabric uses this kernel's policy, operating mode and
        # process registry. Planning never grants execution by itself; every
        # provider operation enters through execute_software_sync().
        self.software_fabric = self._build_software_fabric()

        # Start emergency cancellation listener
        self._emergency_task = None
        self._start_emergency_listener()

    def _build_software_fabric(self):
        try:
            from pathlib import Path
            from friday_core.software_fabric import (
                PostgresIdempotencyStore,
                SoftwareFabricExecutor,
                SoftwareRegistry,
            )
            from friday_core.software_fabric.adapters import ComfyUIAdapter, FFmpegAdapter
            from friday_core.software_fabric.ledger import PostgresWorkLedger

            manifests = Path(__file__).resolve().parents[1] / "software_fabric" / "manifests"
            registry = SoftwareRegistry.from_directory(manifests)
            adapters = {}
            ffmpeg = registry.provider("ffmpeg")
            if ffmpeg is not None and ffmpeg.available:
                adapters["ffmpeg"] = FFmpegAdapter(process_registry=self)
            comfy = registry.provider("comfyui")
            if comfy is not None:
                comfy_adapter = ComfyUIAdapter(comfy.endpoint or "http://127.0.0.1:8188")
                if comfy_adapter.health():
                    registry.set_provider_availability("comfyui", True)
                    adapters["comfyui"] = comfy_adapter
            return SoftwareFabricExecutor(
                registry, adapters, policy=self._policy, process_registry=self,
                ledger=PostgresWorkLedger(),
                idempotency_store=PostgresIdempotencyStore(),
            )
        except Exception as exc:  # noqa: BLE001 — optional providers cannot break kernel boot
            logger.warning(f"[software-fabric] initialization failed: {exc}")
            return None

    def execute_software_sync(
        self,
        capability_id: str,
        arguments: dict[str, Any],
        *,
        workspace: str,
        context: TurnContext | None = None,
        run_id: str | None = None,
        timeout_seconds: int = 120,
        idempotency_key: str | None = None,
    ):
        """Authorize and execute one typed local-software capability."""
        if self.software_fabric is None:
            raise RuntimeError("Local Software Fabric is unavailable")
        ctx = context or TurnContext(source="pc")
        execution_options = {
            "workspace": workspace,
            "mode": self.modes.get_mode().value,
            "user_text": ctx.user_text,
            "source": ctx.source,
            "run_id": run_id,
            "timeout_seconds": timeout_seconds,
        }
        if idempotency_key is not None:
            execution_options["idempotency_key"] = idempotency_key
        return self.software_fabric.execute(
            capability_id, arguments, **execution_options,
        )

    def _start_emergency_listener(self) -> None:
        """Subscribe to Redis emergency cancel channel to abort all running processes."""
        import asyncio
        from friday_core.queue import get_redis_pool

        async def _listen():
            while True:
                pool = None
                pubsub = None
                try:
                    pool = await get_redis_pool()
                    pubsub = pool.pubsub()
                    await pubsub.subscribe("friday:emergency_cancel")
                    logger.info("[kernel] Subscribed to emergency cancel channel.")
                    async for message in pubsub.listen():
                        if message["type"] == "message":
                            self.cancel_all_runs()
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    logger.debug(f"[kernel] Emergency listener reconnecting: {e}")
                    await asyncio.sleep(5)
                finally:
                    if pubsub is not None:
                        try:
                            await pubsub.aclose()
                        except Exception as e:
                            logger.debug(f"[kernel] Could not close emergency pubsub: {e}")
                    if pool is not None:
                        try:
                            await pool.aclose()
                        except Exception as e:
                            logger.debug(f"[kernel] Could not close emergency Redis pool: {e}")

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._emergency_task = loop.create_task(_listen())

    async def aclose(self) -> None:
        """Stop background listeners and cancel any registered subprocesses."""
        import asyncio

        task = self._emergency_task
        self._emergency_task = None
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        self.cancel_all_runs()

    def register_process(self, run_id: str, popen_obj: Any) -> None:
        """Register a subprocess handle to the active cancellation registry."""
        if not run_id:
            return
        if run_id not in self._cancellations:
            self._cancellations[run_id] = set()
        self._cancellations[run_id].add(popen_obj)
        logger.debug(f"[kernel] Registered process {popen_obj.pid} for run {run_id}")

    def unregister_process(self, run_id: str, popen_obj: Any) -> None:
        """Remove a completed subprocess handle from the cancellation registry."""
        if not run_id or run_id not in self._cancellations:
            return
        self._cancellations[run_id].discard(popen_obj)
        if not self._cancellations[run_id]:
            self._cancellations.pop(run_id, None)
        logger.debug(f"[kernel] Unregistered process {popen_obj.pid} for run {run_id}")

    def cancel_run(self, run_id: str) -> None:
        """Terminate all registered subprocesses under the given run ID."""
        if not run_id or run_id not in self._cancellations:
            return
        logger.warning(f"[kernel] Cancelling run {run_id} — terminating all registered processes.")
        import os
        import signal
        import platform

        for p in list(self._cancellations[run_id]):
            try:
                if platform.system() != "Windows" and hasattr(os, "killpg"):
                    # Kill the entire process group started via os.setsid
                    os.killpg(os.getpgid(p.pid), signal.SIGKILL)
                else:
                    p.kill()
            except Exception:  # noqa: BLE001
                try:
                    p.kill()
                except Exception:
                    pass
        self._cancellations.pop(run_id, None)

    def cancel_all_runs(self) -> None:
        """Emergency abort of all active runs and processes."""
        logger.warning("[kernel] EMERGENCY cancel triggered! Aborting all active runs.")
        for run_id in list(self._cancellations.keys()):
            self.cancel_run(run_id)

    def _load_fastpath_patterns(self) -> None:
        """Scan local workflows directory and load registered patterns to matcher."""
        try:
            from pathlib import Path
            local_dir = Path(os.path.join(os.path.expanduser(os.environ.get("FRIDAY_HOME", "~/.friday")), "workflows"))
            if not local_dir.exists():
                return
            for fbc_file in local_dir.glob("*.fbc"):
                try:
                    from friday_core.kernel.fvpu.program import FBCProgram
                    # Load without full signature verification for speed on startup
                    prog = FBCProgram.load(fbc_file, verify=False)
                    # Register template (the user_text that compiled this program)
                    if prog.instructions:
                        user_text_val = None
                        for inst in prog.instructions:
                            if inst.op == "LOAD" and inst.args and inst.args[0] == "user_text":
                                user_text_val = inst.args[1]
                                break
                        if user_text_val:
                            self._fastpath_matcher.register_pattern(user_text_val, prog.name)
                except Exception as _e:
                    logger.warning(f"[kernel] Failed to load pattern from {fbc_file.name}: {_e}")
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[kernel] Failed to scan workflows for pattern loading: {e}")

    # ── FastPath Interceptor API — called from Orchestrator ─────────────────────

    def execute_fastpath_sync(self, user_text: str, source: str) -> TurnOutput | None:
        """Checks if user query matches a FastPath workflow; executes it on FVPU.

        In enforce mode, bypasses LLM and returns TurnOutput.
        In shadow mode, runs validation & log comparison but returns None (runs legacy/LLM).
        In off mode, returns None.
        """
        if self._fvpu_mode == "off":
            return None

        # 1. Match intent
        match = self._fastpath_matcher.match(user_text)
        if not match:
            return None

        wf_name, extracted_inputs = match
        logger.info(f"[kernel] FastPath match: '{user_text}' -> workflow '{wf_name}'")

        # 2-3. Resolve compatibility and verify against one atomic schema
        # generation. Refresh can proceed immediately after verification;
        # every CALL is still recompiled against the current registry before
        # dispatch, so a removed or changed tool fails closed.
        with self._schema_state_lock:
            program = self._fastpath_cache.get(wf_name)
            if not program:
                logger.warning(f"[kernel] Program '{wf_name}' matched but not found in cache.")
                return None
            try:
                self._verifier.verify_or_raise(program)
            except VerifierError as ve:
                logger.error(f"[kernel] FastPath program verification failed: {ve}")
                return None

        # Check operating mode restrictions
        op_mode = self.modes.get_mode()
        if op_mode == OperatingMode.LOCKED:
            logger.warning("[kernel] LOCKED mode active. FastPath mutations blocked.")
            return None
        if op_mode == OperatingMode.EMERGENCY:
            logger.warning("[kernel] EMERGENCY mode active. FastPath blocked.")
            return None

        run_id = uuid.uuid4().hex[:12]

        if self._fvpu_mode == "shadow":
            # Shadow execution: run in background or separate thread, return None so LLM runs
            logger.debug(f"[kernel/shadow] Simulating FastPath execution for workflow '{wf_name}'")
            return None

        # Enforce execution
        logger.info(f"[kernel/enforce] Executing FastPath program '{wf_name}' on FVPU (run: {run_id})")

        # 4. Prepare Context
        ctx = TurnContext(
            source=source,
            user_text=user_text,
            conversation_id=None,
        )
        db_run_id = self._create_execution_run(ctx, program, run_id)

        # 5. Build interpreter with tool dispatch that routes back through kernel safety
        tool_events: list[ToolEvent] = []

        def dispatch_fn(
            tool_name: str,
            arguments: dict,
            instruction=None,
            attempt: int = 1,
        ) -> str:
            # We create an ExecutionStep on the fly for each opcode CALL
            try:
                raw_call = {"name": tool_name, "arguments": arguments}
                if instruction is not None:
                    raw_call["retry_policy"] = instruction.kwargs.get("retry_policy")
                    idempotency_key = instruction.kwargs.get("idempotency_key")
                    if idempotency_key is not None:
                        raw_call["idempotency_key"] = idempotency_key
                step = self._compiler.compile_step(raw_call, source=source)
                step.retries = max(0, attempt - 1)
            except CompilerError as ce:
                logger.error(f"[kernel/fvpu] Step compilation failed: {ce}")
                raise StepPermanentExecutionError(str(ce)) from ce

            # Verify R1/R2/R3 operating mode rules
            if op_mode == OperatingMode.AWAY and step.risk in ("R1", "R2", "R3"):
                # AWAY mode: enforce approval rules strictly
                self._adapter.set_current_user_text(user_text)
                policy_result = self._policy.check(step, user_text=user_text, source=source)
                if not policy_result.allowed:
                    raise StepPermanentExecutionError(policy_result.reason)

            # Step Executor
            executor = StepExecutor(
                adapter=self._adapter,
                event_bus=self._event_bus,
                run_id=db_run_id or run_id,
            )

            # Scheduler routing
            conv_id = None
            res = self._scheduler.route(
                step=step,
                executor_fn=lambda: executor.execute_sync(
                    step,
                    conversation_id=conv_id,
                    request_id=run_id,
                    raise_on_error=instruction is not None,
                ),
                conversation_id=conv_id,
            )

            # Record event for final TurnOutput
            tool_events.append(ToolEvent(
                name=tool_name,
                args=arguments,
                result=str(res),
                risk_level=step.risk,
            ))
            return res

        # 6. Execute FVM
        fvpu_ctx = FVPUContext.from_invocation(
            constants=extracted_inputs,
            inputs=extracted_inputs,
            source=source,
            user_mode=op_mode.value,
        )
        interpreter = FVPUInterpreter(
            dispatch_fn=dispatch_fn,
            dispatch_instruction_fn=dispatch_fn,
            event_bus=self._event_bus,
        )

        try:
            program_result = interpreter.run(program, fvpu_ctx)
            self._complete_execution_run(db_run_id, program_result)
        except (FVPUCancelled, FVPUError) as e:
            logger.error(f"[kernel/fvpu] Execution failed: {e}")
            self._complete_execution_run(db_run_id, f"Failed: {e}")
            program_result = f"Error: {e}"

        return TurnOutput(
            display_text=program_result,
            speech_text=program_result,
            tool_events=tool_events,
            raw_content=program_result,
        )

    # ── Primary API — called from Brain ────────────────────────────────────────

    def execute_tool_sync(
        self,
        tool: str,
        arguments: dict[str, Any],
        context: TurnContext | None = None,
    ) -> str:
        """Compile, validate, schedule and execute one tool call.

        This is the boundary called by Brain instead of self.tools.call().
        It is synchronous so it integrates with Brain's existing sync model.

        In shadow mode:
            - Legacy tools.call() runs first and returns the real result.
            - Kernel validates in the background and logs divergences.

        In enforce mode:
            - Kernel is the only execution path.
            - Policy violations return an error string to the Brain.

        Args:
            tool: Tool name (e.g. 'get_time', 'run_shell').
            arguments: Tool arguments dict.
            context: TurnContext with source, conversation_id, etc.

        Returns:
            Result string (tool output, error, or needs-approval message).
        """
        ctx = context or TurnContext()
        run_id = uuid.uuid4().hex[:12]

        if self._mode == "shadow":
            return self._shadow_execute(tool, arguments, ctx, run_id)
        else:
            return self._enforce_execute(tool, arguments, ctx, run_id)

    # ── Shadow mode ───────────────────────────────────────────────────────────

    def _shadow_execute(
        self,
        tool: str,
        arguments: dict[str, Any],
        ctx: TurnContext,
        run_id: str,
    ) -> str:
        """Shadow mode: legacy path is authoritative, kernel logs validation."""
        # 1. Run legacy path (no behaviour change)
        self._adapter.set_current_user_text(ctx.user_text)
        legacy_result = self._adapter.call(tool, arguments)

        # 2. Run kernel validation asynchronously (best-effort, never blocks user)
        try:
            raw_call = {"name": tool, "arguments": arguments}
            step = self._compiler.compile_step(raw_call, source=ctx.source)
            user_text = ctx.user_text or self._adapter.get_current_user_text()
            policy_result = self._policy.check(step, user_text=user_text, source=ctx.source)

            if not policy_result.allowed:
                logger.warning(
                    f"[kernel/shadow] Policy WOULD have blocked '{tool}': {policy_result.reason}"
                )
            else:
                logger.debug(f"[kernel/shadow] '{tool}' → OK ({step.risk}, {policy_result.reason})")

        except CompilerError as e:
            logger.warning(f"[kernel/shadow] Compiler reject for '{tool}': {e}")
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[kernel/shadow] Validation error for '{tool}': {e}")

        return legacy_result

    # ── Enforce mode ──────────────────────────────────────────────────────────

    @staticmethod
    def _with_confirmation_marker(text: str, confirmation_id: str | None) -> str:
        """Ensure a confirmation_id the caller needs in order to retry is
        actually present in the returned text.

        PolicyEngine.check()'s R3 DENY reason happens to embed
        "REQUIRES_CONFIRMATION:{cid}" itself, but its R2 NEEDS_APPROVAL
        reason does not (it only sets the separate confirmation_id field) —
        this silently broke the whole "ask the user, then retry with
        confirmation_id" flow for R2 in enforce mode: the id was generated
        and stored in PendingConfirmation, but never surfaced to whoever
        needs to approve/retry it. Append it whenever present and not
        already embedded, regardless of which risk tier produced it.
        """
        if confirmation_id and f"REQUIRES_CONFIRMATION:{confirmation_id}" not in text:
            return f"{text} REQUIRES_CONFIRMATION:{confirmation_id}"
        return text

    def _enforce_execute(
        self,
        tool: str,
        arguments: dict[str, Any],
        ctx: TurnContext,
        run_id: str,
    ) -> str:
        """Enforce mode: kernel is the sole execution path."""
        # Read the operating mode ONCE and reuse it below — it used to be read
        # twice per call (EMERGENCY check, then LOCKED check), each a
        # synchronous Redis round-trip. ModeManager.get_mode() is now itself
        # cached with a short TTL (see modes.py), so this is defence in depth,
        # not the only fix.
        op_mode = self.modes.get_mode()
        if op_mode == OperatingMode.EMERGENCY:
            return "Error: Mutations disabled in EMERGENCY mode."

        # 1. Compile
        try:
            raw_call = {"name": tool, "arguments": arguments}
            plan = self._compiler.compile_plan(
                [raw_call],
                ctx,
                kernel_mode=self._mode,
                operating_mode=op_mode.value,
            )
            step = plan.steps[0]
        except CompilerError as e:
            logger.error(f"[kernel/enforce] Compiler rejected '{tool}': {e}")
            return f"Error: Cannot execute '{tool}'. {e}"

        # Check LOCKED mode mutation block
        if op_mode == OperatingMode.LOCKED and step.risk != "R0":
            return f"Error: Mutation tool '{tool}' blocked in LOCKED mode."

        # 2. Policy check
        self._adapter.set_current_user_text(ctx.user_text)
        user_text = ctx.user_text or self._adapter.get_current_user_text()
        policy_result = self._policy.check(step, user_text=user_text, source=ctx.source)

        if policy_result.decision == PolicyDecision.DENY:
            logger.warning(f"[kernel/enforce] Policy DENIED '{tool}': {policy_result.reason}")
            return self._with_confirmation_marker(f"Error: {policy_result.reason}",
                                                   policy_result.confirmation_id)

        if policy_result.decision == PolicyDecision.NEEDS_APPROVAL:
            logger.info(f"[kernel/enforce] '{tool}' needs approval: {policy_result.confirmation_id}")
            return self._with_confirmation_marker(policy_result.reason, policy_result.confirmation_id)

        conv_id = str(ctx.conversation_id) if ctx.conversation_id else None

        # R0 tools are read-only by definition (ToolRegistry.get_risk_level:
        # "safe read-only operations") — no state changes, nothing to approve,
        # nothing an audit trail protects against. They are also the tools
        # called MOST often (get_time, recall, phone_status, list_directory...).
        # The full execution-run bookkeeping below is 2-3 synchronous Postgres
        # round-trips plus a FastPath-promotion query, is write-only today
        # (nothing reads ExecutionRun/ExecutionStepRecord for R0 — the
        # dashboard doesn't, and the promoter only cares about mutating
        # sequences), and every call is ALSO already captured in
        # logs/audit.jsonl by ToolRegistry.call() regardless of kernel mode.
        # Skipping it here removes pure overhead from the hottest, cheapest
        # class of tool call without touching the audit trail that actually
        # matters (R1-R3, still fully recorded below).
        if step.risk == "R0":
            executor = StepExecutor(
                adapter=self._adapter,
                event_bus=self._event_bus,
                run_id=run_id,
                record_to_db=False,
                on_timeout=lambda: self.cancel_run(run_id),
            )
            return self._scheduler.route(
                step=step,
                executor_fn=lambda: executor.execute_sync(
                    step,
                    conversation_id=conv_id,
                    request_id=run_id,
                ),
                conversation_id=conv_id,
            )

        # 3. Create execution run record
        db_run_id = self._create_execution_run(ctx, plan, run_id)

        # 4. Build executor for this step
        executor = StepExecutor(
            adapter=self._adapter,
            event_bus=self._event_bus,
            run_id=db_run_id or run_id,
            on_timeout=lambda: self.cancel_run(db_run_id or run_id),
        )

        # 5. Schedule and execute
        result = self._scheduler.route(
            step=step,
            executor_fn=lambda: executor.execute_sync(
                step,
                conversation_id=conv_id,
                request_id=run_id,
            ),
            conversation_id=conv_id,
        )

        # 6. Update run state
        self._complete_execution_run(db_run_id, result, user_text)

        return result

    # ── DB helpers ────────────────────────────────────────────────────────────

    @staticmethod
    def _compile_evidence(executable: Any) -> dict[str, Any]:
        """Serialize a plan or signed FBC program into JSON-native evidence."""
        if isinstance(executable, ExecutionPlan):
            return executable.model_dump(mode="json")

        from friday_core.kernel.fvpu.program import FBCProgram

        if isinstance(executable, FBCProgram):
            return {
                "kind": "fbc_program",
                "name": executable.name,
                "version": executable.version,
                "policy_version": executable.policy_version,
                "tool_schema_hash": executable.tool_schema_hash,
                "compile_snapshot": executable.compile_snapshot,
            }

        # Compatibility for callers that have not yet moved from the old
        # one-step helper contract. New runtime paths always pass a full plan.
        if isinstance(executable, ExecutionStep):
            return {
                "kind": "legacy_step",
                "tool": executable.tool,
                "risk": executable.risk,
            }
        raise TypeError(f"Unsupported execution evidence: {type(executable).__name__}")

    def _create_execution_run(self, ctx: TurnContext, executable: Any, run_id: str) -> str | None:
        """Create an ExecutionRun DB record and return its ID string."""
        from friday_core.database import run_db_sync, async_session_maker, ExecutionRun

        compiled_plan = self._compile_evidence(executable)

        async def _create():
            async with async_session_maker() as session:
                run = ExecutionRun(
                    conversation_id=ctx.conversation_id,
                    source=ctx.source,
                    response_mode=ctx.response_mode,
                    user_text=ctx.user_text,
                    state="running",
                    kernel_mode=self._mode,
                    compiled_plan=compiled_plan,
                    started_at=datetime.datetime.utcnow(),
                )
                session.add(run)
                await session.commit()
                return str(run.id)

        try:
            return run_db_sync(_create())
        except Exception:  # noqa: BLE001
            return None

    def _complete_execution_run(self, run_id: str | None, result: str, user_text: str | None = None) -> None:
        """Mark an ExecutionRun as completed."""
        if not run_id:
            return
        from friday_core.database import run_db_sync, async_session_maker, ExecutionRun

        async def _update():
            try:
                rid = uuid.UUID(run_id)
            except ValueError:
                return
            async with async_session_maker() as session:
                run = await session.get(ExecutionRun, rid)
                if run:
                    run.state = "completed"
                    run.completed_at = datetime.datetime.utcnow()
                    await session.commit()

        try:
            run_db_sync(_update())
        except Exception:  # noqa: BLE001
            pass

        # Trigger FastPath promotion evaluation if run completed successfully
        if user_text and self._fvpu_mode != "off":
            try:
                self._fastpath_promoter.record_and_evaluate(user_text, run_id)
            except Exception as e:  # noqa: BLE001
                logger.warning(f"[kernel] Promoter record_and_evaluate failed: {e}")

    # ── Passthrough helpers (Brain compatibility) ──────────────────────────────

    def get_risk_level(self, name: str) -> str:
        """Passthrough to registry (Brain uses this for TurnOutput risk_level)."""
        return self._registry.get_risk_level(name)

    def invalidate_schema_cache(self) -> None:
        """Refresh every schema-dependent compiler and verifier component."""
        with self._schema_state_lock:
            self._registry.invalidate_cache()
            schemas = self.schemas()
            self._fbc_compiler.update_tool_schemas(schemas)
            self._fastpath_cache.set_compatibility(
                self._fbc_compiler.schema_hash,
                self._fbc_compiler.policy_version,
            )
            self._verifier = FBCVerifier(known_tools=self._registry.known_tools())

    @property
    def mode(self) -> str:
        return self._mode
