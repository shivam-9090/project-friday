"""Failure classification, bounded retry support, and provider circuit breakers."""
from __future__ import annotations

import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Callable

import httpx

from .models import (
    CircuitBreakerPolicy,
    FailureClassification,
    SoftwareExecutionEvidence,
)


class TransientProviderError(RuntimeError):
    """An adapter failure that may succeed when retried."""


class PermanentProviderError(RuntimeError):
    """An adapter failure that must not be retried without changing the request."""


def classify_exception(exc: BaseException) -> FailureClassification:
    if isinstance(exc, PermanentProviderError):
        return "permanent"
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        return "transient" if status == 429 or status >= 500 else "permanent"
    if isinstance(exc, (
        TransientProviderError,
        TimeoutError,
        ConnectionError,
        subprocess.TimeoutExpired,
        httpx.TimeoutException,
        httpx.TransportError,
    )):
        return "transient"
    return "permanent"


def classify_evidence(evidence: SoftwareExecutionEvidence) -> FailureClassification:
    if evidence.success:
        return "none"
    if evidence.timed_out:
        return "transient"
    return "permanent"


class CircuitOpenError(RuntimeError):
    def __init__(self, provider_id: str, retry_after_seconds: float):
        self.provider_id = provider_id
        self.retry_after_seconds = max(0.0, retry_after_seconds)
        super().__init__(
            f"provider circuit is open: {provider_id}; "
            f"retry after {self.retry_after_seconds:.2f}s"
        )


@dataclass
class _CircuitState:
    failure_count: int = 0
    opened_at: float | None = None
    half_open_inflight: bool = False


class ProviderCircuitBreaker:
    """Thread-safe provider circuits with a single half-open recovery probe."""

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._lock = threading.RLock()
        self._states: dict[str, _CircuitState] = {}

    def before_call(self, provider_id: str, policy: CircuitBreakerPolicy) -> None:
        with self._lock:
            state = self._states.setdefault(provider_id, _CircuitState())
            if state.opened_at is None:
                return
            elapsed = self._clock() - state.opened_at
            if elapsed < policy.recovery_timeout_seconds:
                raise CircuitOpenError(
                    provider_id, policy.recovery_timeout_seconds - elapsed
                )
            if state.half_open_inflight:
                raise CircuitOpenError(provider_id, 0.0)
            state.half_open_inflight = True

    def record_success(self, provider_id: str) -> None:
        with self._lock:
            self._states[provider_id] = _CircuitState()

    def record_transient_failure(
        self,
        provider_id: str,
        policy: CircuitBreakerPolicy,
    ) -> None:
        with self._lock:
            state = self._states.setdefault(provider_id, _CircuitState())
            state.failure_count += 1
            state.half_open_inflight = False
            if state.opened_at is not None or state.failure_count >= policy.failure_threshold:
                state.failure_count = max(state.failure_count, policy.failure_threshold)
                state.opened_at = self._clock()

    def record_neutral(self, provider_id: str) -> None:
        """Release a half-open probe that never reached the provider."""
        with self._lock:
            state = self._states.setdefault(provider_id, _CircuitState())
            state.half_open_inflight = False

    def state(self, provider_id: str) -> tuple[int, bool, bool]:
        """Return failure count, open state, and half-open probe state."""
        with self._lock:
            state = self._states.get(provider_id, _CircuitState())
            return (
                state.failure_count,
                state.opened_at is not None,
                state.half_open_inflight,
            )
