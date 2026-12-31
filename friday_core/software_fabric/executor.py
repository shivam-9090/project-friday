"""Kernel-policy boundary for executing planned local-software capabilities."""
from __future__ import annotations

import hashlib
import json
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from friday_core.kernel.models import ExecutionStep
from friday_core.kernel.policy import PolicyDecision, PolicyEngine

from .idempotency import IdempotencyStore
from .models import RetryPolicy, SoftwareExecutionEvidence
from .registry import SoftwareRegistry
from .resilience import (
    ProviderCircuitBreaker,
    classify_evidence,
    classify_exception,
)
from .resource_scheduler import ResourceScheduler


class FabricAuthorizationError(PermissionError):
    pass


class SoftwareFabricExecutor:
    def __init__(
        self,
        registry: SoftwareRegistry,
        adapters: dict[str, Any],
        *,
        policy: PolicyEngine | None = None,
        process_registry: Any = None,
        ledger: Any = None,
        resource_scheduler: ResourceScheduler | None = None,
        idempotency_store: IdempotencyStore | None = None,
        circuit_breaker: ProviderCircuitBreaker | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        self.registry = registry
        self.adapters = dict(adapters)
        self.policy = policy or PolicyEngine(cfg=None)
        self.process_registry = process_registry
        self.ledger = ledger
        self.resource_scheduler = resource_scheduler or ResourceScheduler()
        self.idempotency_store = idempotency_store
        self.circuit_breaker = circuit_breaker or ProviderCircuitBreaker()
        self._sleep = sleep_fn

    @staticmethod
    def _fingerprint(provider, capability, arguments, workspace, mode) -> str:
        payload = {
            "provider_id": provider.id,
            "provider_version": provider.version,
            "capability_id": capability.id,
            "arguments": arguments,
            "workspace": str(Path(workspace).expanduser().resolve(strict=False)),
            "mode": mode,
        }
        try:
            encoded = json.dumps(
                payload, sort_keys=True, separators=(",", ":"),
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "software arguments must be JSON-serializable for idempotency"
            ) from exc
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def _lease_seconds(timeout_seconds: int, retry_policy: RetryPolicy) -> int:
        delay = retry_policy.initial_backoff_seconds
        backoff_total = 0.0
        for _ in range(max(0, retry_policy.max_attempts - 1)):
            backoff_total += min(delay, retry_policy.max_backoff_seconds)
            delay *= retry_policy.backoff_multiplier
        return max(
            30,
            int(timeout_seconds * retry_policy.max_attempts + backoff_total + 30),
        )

    def _mark_idempotency_failed(
        self,
        idempotency_key: str | None,
        run_id: str,
        error: str,
    ) -> None:
        if idempotency_key is not None and self.idempotency_store is not None:
            self.idempotency_store.fail(idempotency_key, run_id, error)

    def _ledger_fail(self, ledger_id: str | None, error: str) -> None:
        if ledger_id is not None:
            self.ledger.fail(ledger_id, error)

    def execute(
        self,
        capability_id: str,
        arguments: dict[str, Any],
        *,
        workspace: str | Path,
        mode: str = "LOCAL",
        user_text: str = "",
        source: str = "pc",
        run_id: str | None = None,
        timeout_seconds: int = 120,
        idempotency_key: str | None = None,
    ) -> SoftwareExecutionEvidence:
        resolved = self.registry.resolve(capability_id)
        if resolved is None:
            raise KeyError(f"unknown software capability: {capability_id}")
        provider, capability = resolved
        if not provider.available:
            raise RuntimeError(f"software provider is unavailable: {provider.id}")
        if mode not in capability.modes:
            raise FabricAuthorizationError(
                f"capability {capability_id} is not allowed in {mode} mode"
            )
        if capability.requires_workspace and not str(workspace):
            raise FabricAuthorizationError(f"capability {capability_id} requires a workspace")
        if not isinstance(timeout_seconds, int) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be a positive integer")

        if idempotency_key is not None:
            if not isinstance(idempotency_key, str) or not idempotency_key.strip():
                raise ValueError("idempotency_key must be a non-empty string")
            idempotency_key = idempotency_key.strip()
            if len(idempotency_key) > 128:
                raise ValueError("idempotency_key must be at most 128 characters")
            if self.idempotency_store is None:
                raise RuntimeError("durable idempotency store is unavailable")

        run_id = run_id or uuid.uuid4().hex[:12]
        policy_step = ExecutionStep(
            id=run_id,
            tool=f"software:{capability_id}",
            arguments=arguments,
            risk=capability.risk,
            timeout_seconds=timeout_seconds,
            device="pc",
        )
        decision = self.policy.check(policy_step, user_text=user_text, source=source)
        if decision.decision != PolicyDecision.ALLOW:
            confirmation = f" confirmation_id={decision.confirmation_id}" if decision.confirmation_id else ""
            raise FabricAuthorizationError(decision.reason + confirmation)

        adapter = self.adapters.get(provider.id)
        if adapter is None:
            raise RuntimeError(f"no execution adapter registered for provider: {provider.id}")

        if idempotency_key is not None:
            claim = self.idempotency_store.claim(
                key=idempotency_key,
                fingerprint=self._fingerprint(
                    provider, capability, arguments, workspace, mode,
                ),
                provider_id=provider.id,
                capability_id=capability_id,
                run_id=run_id,
                lease_seconds=self._lease_seconds(
                    timeout_seconds, capability.retry_policy,
                ),
            )
            if claim.status == "replay":
                evidence = SoftwareExecutionEvidence.model_validate(claim.evidence)
                return evidence.model_copy(update={
                    "idempotency_key": idempotency_key,
                    "idempotency_replayed": True,
                })

        try:
            self.circuit_breaker.before_call(provider.id, provider.circuit_breaker)
        except Exception as exc:
            self._mark_idempotency_failed(idempotency_key, run_id, str(exc))
            raise

        ledger_id = None
        try:
            if self.ledger is not None:
                ledger_id = self.ledger.start(
                    run_id=run_id,
                    provider_id=provider.id,
                    capability_id=capability_id,
                    operation=capability.operation,
                    workspace=workspace,
                    arguments=arguments,
                )
        except Exception as exc:
            self.circuit_breaker.record_neutral(provider.id)
            self._mark_idempotency_failed(idempotency_key, run_id, str(exc))
            raise

        retry_policy = capability.retry_policy
        delay = retry_policy.initial_backoff_seconds
        for attempt in range(1, retry_policy.max_attempts + 1):
            try:
                lease = self.resource_scheduler.acquire(
                    run_id, capability.resources, workspace,
                )
            except Exception as exc:
                self.circuit_breaker.record_neutral(provider.id)
                error = f"{type(exc).__name__}: {exc}"
                self._ledger_fail(ledger_id, error)
                self._mark_idempotency_failed(idempotency_key, run_id, error)
                raise

            try:
                with lease:
                    evidence = adapter.execute(
                        capability_id,
                        arguments,
                        workspace=workspace,
                        run_id=run_id,
                        timeout_seconds=timeout_seconds,
                    )
            except Exception as exc:
                classification = classify_exception(exc)
                if classification == "transient" and attempt < retry_policy.max_attempts:
                    self._sleep(min(delay, retry_policy.max_backoff_seconds))
                    delay *= retry_policy.backoff_multiplier
                    continue
                if classification == "transient":
                    self.circuit_breaker.record_transient_failure(
                        provider.id, provider.circuit_breaker,
                    )
                else:
                    self.circuit_breaker.record_success(provider.id)
                error = f"{type(exc).__name__}: {exc}"
                self._ledger_fail(ledger_id, error)
                self._mark_idempotency_failed(idempotency_key, run_id, error)
                raise

            if not isinstance(evidence, SoftwareExecutionEvidence):
                self.circuit_breaker.record_success(provider.id)
                if ledger_id is not None:
                    self.ledger.complete(ledger_id, evidence)
                return evidence

            classification = classify_evidence(evidence)
            evidence = evidence.model_copy(update={
                "resource_admission": lease.admission,
                "attempt_count": attempt,
                "failure_classification": classification,
                "idempotency_key": idempotency_key,
            })
            if classification == "transient" and attempt < retry_policy.max_attempts:
                self._sleep(min(delay, retry_policy.max_backoff_seconds))
                delay *= retry_policy.backoff_multiplier
                continue

            if classification == "transient":
                self.circuit_breaker.record_transient_failure(
                    provider.id, provider.circuit_breaker,
                )
            else:
                self.circuit_breaker.record_success(provider.id)

            if evidence.success and idempotency_key is not None:
                self.idempotency_store.complete(
                    idempotency_key,
                    run_id,
                    evidence.model_dump(mode="json"),
                )
            elif not evidence.success:
                self._mark_idempotency_failed(
                    idempotency_key,
                    run_id,
                    evidence.error or "software execution was not verified",
                )
            if ledger_id is not None:
                self.ledger.complete(ledger_id, evidence)
            return evidence

        raise AssertionError("retry loop exhausted without a terminal result")
