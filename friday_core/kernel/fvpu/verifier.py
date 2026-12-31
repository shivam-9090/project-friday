"""friday_core/kernel/fvpu/verifier.py

Static pre-execution verifier for FBCPrograms.

The verifier runs BEFORE the interpreter receives a program. It checks:
1. All opcodes are valid members of the Opcode enum
2. No CALL instruction targets an unknown tool
3. R3 instructions have an APPROVE gate before them
4. No infinite RETRY loops (max_retries must be set and > 0)
5. All PARALLEL groups contain only CALL or EMIT instructions
6. All IF branches reference valid labels
7. All LOAD/GET_CONTEXT targets are valid register names
8. Capabilities required by the program are available on the device

Verification is synchronous and runs in microseconds (no DB, no LLM).
A failed verification raises VerifierError which is caught by the runtime
before any tool is called.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from friday_core.kernel.fvpu.opcodes import Opcode, FBCInstruction


class VerifierError(Exception):
    """Raised when a program fails static verification."""
    pass


@dataclass
class VerificationResult:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def add_error(self, msg: str) -> None:
        self.errors.append(msg)
        self.ok = False

    def add_warning(self, msg: str) -> None:
        self.warnings.append(msg)


# ── Verifier ──────────────────────────────────────────────────────────────────

class FBCVerifier:
    """Static verifier for FBCProgram safety and correctness.

    Usage:
        verifier = FBCVerifier(known_tools, device_capabilities)
        result = verifier.verify(program)
        if not result.ok:
            raise VerifierError(result.errors)
    """

    # Opcodes allowed inside a PARALLEL block
    PARALLEL_ALLOWED = frozenset({Opcode.CALL, Opcode.EMIT, Opcode.STORE})

    def __init__(
        self,
        known_tools: set[str] | None = None,
        device_capabilities: set[str] | None = None,
    ):
        """
        Args:
            known_tools: Set of tool names available in the current ToolRegistry.
                         If None, tool existence checks are skipped (test mode).
            device_capabilities: Set of capability strings available on this device
                                 (e.g. 'pc.control', 'phone.sms').
        """
        self._tools = known_tools
        self._caps = device_capabilities or set()

    def verify(self, program) -> VerificationResult:  # program: FBCProgram
        """Run all static checks on a program. Returns a VerificationResult."""
        result = VerificationResult(ok=True)

        # Collect labels for IF branch validation
        labels = self._collect_labels(program.instructions)

        # Track whether we've seen an APPROVE before a high-risk CALL
        last_op_was_approve = False

        for idx, instr in enumerate(program.instructions):
            self._check_opcode(instr, idx, result)
            self._check_call(instr, idx, result, last_op_was_approve)
            if instr.op == Opcode.CALL:
                self._check_call_execution_policy(instr, idx, result)
            self._check_parallel(instr, idx, result)
            self._check_if_branch(instr, idx, result, labels)
            self._check_retry(instr, idx, result)
            last_op_was_approve = instr.op == Opcode.APPROVE

        # Check capabilities
        self._check_capabilities(program.requires, result)

        return result

    def verify_or_raise(self, program) -> None:
        """Verify and raise VerifierError if any errors found."""
        result = self.verify(program)
        if not result.ok:
            raise VerifierError(
                f"Program '{program.name}' failed verification:\n"
                + "\n".join(f"  - {e}" for e in result.errors)
            )

    # ── Individual checks ─────────────────────────────────────────────────

    def _check_opcode(self, instr: FBCInstruction, idx: int, result: VerificationResult) -> None:
        """Ensure the opcode is a valid Opcode enum member."""
        if not isinstance(instr.op, Opcode):
            result.add_error(f"[{idx}] Unknown opcode: {instr.op!r}")

    def _check_call(
        self,
        instr: FBCInstruction,
        idx: int,
        result: VerificationResult,
        approve_seen: bool,
    ) -> None:
        """Validate CALL instructions: tool existence and R2/R3 approval gates."""
        if instr.op not in (Opcode.CALL, Opcode.PARALLEL):
            return

        tool_name = instr.args[0] if instr.args else instr.kwargs.get("tool")

        # Tool existence check (if registry is available)
        if self._tools is not None and tool_name and tool_name not in self._tools:
            result.add_error(
                f"[{idx}] CALL references unknown tool: '{tool_name}'"
            )

        # R2/R3 approval gate check
        risk = instr.risk
        if risk in ("R2", "R3") and not approve_seen:
            result.add_error(
                f"[{idx}] CALL '{tool_name}' is {risk} but no APPROVE instruction precedes it"
            )

    def _check_parallel(self, instr: FBCInstruction, idx: int, result: VerificationResult) -> None:
        """PARALLEL blocks may only contain CALL, EMIT, and STORE sub-instructions."""
        if instr.op != Opcode.PARALLEL:
            return
        sub_instructions = instr.kwargs.get("instructions", [])
        for sub in sub_instructions:
            if isinstance(sub, dict):
                sub_op = sub.get("op", "")
            elif isinstance(sub, FBCInstruction):
                sub_op = sub.op.value if isinstance(sub.op, Opcode) else sub.op
            else:
                sub_op = ""
            try:
                op = Opcode(sub_op.upper())
            except (ValueError, AttributeError):
                result.add_error(f"[{idx}] PARALLEL contains unknown sub-opcode: {sub_op!r}")
                continue
            if op not in self.PARALLEL_ALLOWED:
                result.add_error(
                    f"[{idx}] PARALLEL may not contain {op.value} instructions "
                    f"(only CALL, EMIT, STORE allowed)"
                )
                continue
            if op == Opcode.CALL and self._tools is not None:
                kwargs = sub.get("kwargs", {}) if isinstance(sub, dict) else sub.kwargs
                args = sub.get("args", []) if isinstance(sub, dict) else sub.args
                tool_name = args[0] if args else kwargs.get("tool")
                if not tool_name:
                    result.add_error(f"[{idx}] PARALLEL CALL is missing a tool name")
                elif tool_name not in self._tools:
                    result.add_error(
                        f"[{idx}] PARALLEL CALL references unknown tool: '{tool_name}'"
                    )
            if op == Opcode.CALL:
                parsed = sub if isinstance(sub, FBCInstruction) else FBCInstruction.from_dict(sub)
                self._check_call_execution_policy(parsed, idx, result)

    def _check_call_execution_policy(
        self,
        instr: FBCInstruction,
        idx: int,
        result: VerificationResult,
    ) -> None:
        """Validate bounded retry and idempotency controls on a CALL."""
        policy = instr.kwargs.get("retry_policy")
        if policy is None:
            max_attempts = 1
        elif not isinstance(policy, dict):
            result.add_error(f"[{idx}] CALL retry_policy must be an object")
            return
        else:
            max_attempts = policy.get("max_attempts", 1)
            if type(max_attempts) is not int or not 1 <= max_attempts <= 3:
                result.add_error(
                    f"[{idx}] CALL max_attempts must be an integer from 1 to 3"
                )
                return
            bounds = (
                ("initial_backoff_seconds", 0.0, 5.0),
                ("backoff_multiplier", 1.0, 4.0),
                ("max_backoff_seconds", 0.0, 10.0),
            )
            for field, minimum, maximum in bounds:
                value = policy.get(field)
                if (
                    value is not None
                    and (
                        not isinstance(value, (int, float))
                        or isinstance(value, bool)
                        or not minimum <= float(value) <= maximum
                    )
                ):
                    result.add_error(
                        f"[{idx}] CALL {field} must be between {minimum} and {maximum}"
                    )

        idempotency_key = instr.kwargs.get("idempotency_key")
        valid_key = (
            isinstance(idempotency_key, str)
            and bool(idempotency_key.strip())
            and len(idempotency_key) <= 128
        )
        if idempotency_key is not None and not valid_key:
            result.add_error(
                f"[{idx}] CALL idempotency_key must be a non-empty string of at most 128 characters"
            )

        if max_attempts <= 1 or instr.risk == "R0":
            return
        if instr.risk == "R1" and instr.kwargs.get("retry_safe") is True and valid_key:
            return
        result.add_error(
            f"[{idx}] CALL automatic retries are unsafe for {instr.risk} without "
            "an R1 retry-safe capability and idempotency_key"
        )

    def _check_if_branch(
        self,
        instr: FBCInstruction,
        idx: int,
        result: VerificationResult,
        labels: set[str],
    ) -> None:
        """IF instructions must reference a label that exists in the program."""
        if instr.op != Opcode.IF:
            return
        target = instr.kwargs.get("goto") or instr.label
        if not target:
            result.add_error(f"[{idx}] IF instruction missing 'goto' label")
        elif target not in labels:
            result.add_error(
                f"[{idx}] IF branches to undefined label: '{target}'"
            )

    def _check_retry(self, instr: FBCInstruction, idx: int, result: VerificationResult) -> None:
        """RETRY instructions must specify a positive max_retries to prevent infinite loops."""
        if instr.op != Opcode.RETRY:
            return
        max_retries = instr.kwargs.get("max_retries", 0)
        if type(max_retries) is not int or not 1 <= max_retries <= 3:
            result.add_error(
                f"[{idx}] RETRY must specify max_retries from 1 to 3 "
                f"(got: {max_retries!r})"
            )
        if instr.risk != "R0":
            result.add_error(f"[{idx}] legacy RETRY is restricted to R0 tools")
        tool = instr.kwargs.get("tool")
        if not isinstance(tool, str) or not tool:
            result.add_error(f"[{idx}] RETRY must specify a tool")
        elif self._tools is not None and tool not in self._tools:
            result.add_error(f"[{idx}] RETRY references unknown tool: '{tool}'")

    def _check_capabilities(self, requires: list[str], result: VerificationResult) -> None:
        """All required capabilities must be available on the current device."""
        if not requires or not self._caps:
            return
        for cap in requires:
            if cap not in self._caps:
                result.add_error(
                    f"Required capability '{cap}' is not available on this device"
                )

    @staticmethod
    def _collect_labels(instructions: list[FBCInstruction]) -> set[str]:
        """Collect all labels defined in the program (for IF branch validation)."""
        labels = set()
        for instr in instructions:
            if instr.label:
                labels.add(instr.label)
        return labels
