import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from typing import TypeVar

from multi_provider_ai_backend.core.exceptions import (
    CircuitBreakerOpenException,
    ProviderAPIException,
)

T = TypeVar("T")

AsyncOperation = Callable[[], Awaitable[T]]
ClockFunction = Callable[[], float]


class CircuitState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass(frozen=True, slots=True)
class CircuitBreakerPolicy:
    failure_threshold: int = 5
    recovery_timeout: float = 30.0

    def __post_init__(self) -> None:
        if self.failure_threshold < 1:
            raise ValueError("failure_threshold must be at least 1.")

        if not isfinite(self.recovery_timeout) or self.recovery_timeout <= 0:
            raise ValueError("recovery_timeout must be a finite positive number.")


class CircuitBreaker:
    def __init__(
        self,
        provider: str,
        policy: CircuitBreakerPolicy | None = None,
        clock: ClockFunction = time.monotonic,
    ) -> None:
        if not provider.strip():
            raise ValueError("Provider name cannot be empty.")

        self.provider = provider
        self.policy = policy or CircuitBreakerPolicy()
        self.clock = clock

        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.opened_at: float | None = None
        self.probe_in_flight = False

        self._lock = asyncio.Lock()

    async def execute(self, operation: AsyncOperation[T]) -> T:
        is_probe = await self._acquire_permission()

        try:
            result = await operation()

        except ProviderAPIException as exc:
            await self._record_provider_failure(
                retryable=exc.retryable,
                is_probe=is_probe,
            )
            raise

        except BaseException:
            await self._release_probe(is_probe)
            raise

        else:
            await self._record_success(is_probe)
            return result

    async def _acquire_permission(self) -> bool:
        async with self._lock:
            if self.state == CircuitState.OPEN:
                remaining_time = self._remaining_recovery_time()

                if remaining_time > 0:
                    raise CircuitBreakerOpenException(
                        provider=self.provider,
                        retry_after_seconds=remaining_time,
                    )

                self.state = CircuitState.HALF_OPEN

            if self.state == CircuitState.HALF_OPEN:
                if self.probe_in_flight:
                    raise CircuitBreakerOpenException(
                        provider=self.provider,
                        retry_after_seconds=self.policy.recovery_timeout,
                    )

                self.probe_in_flight = True
                return True

            return False

    async def _record_provider_failure(
        self,
        retryable: bool,
        is_probe: bool,
    ) -> None:
        async with self._lock:
            if is_probe and self.state == CircuitState.HALF_OPEN:
                self.probe_in_flight = False

                if retryable:
                    self._open()

                return

            if self.state != CircuitState.CLOSED or not retryable:
                return

            self.failure_count += 1

            if self.failure_count >= self.policy.failure_threshold:
                self._open()

    async def _record_success(self, is_probe: bool) -> None:
        async with self._lock:
            if is_probe and self.state == CircuitState.HALF_OPEN:
                self._close()
                return

            if self.state == CircuitState.CLOSED:
                self.failure_count = 0

    async def _release_probe(self, is_probe: bool) -> None:
        if not is_probe:
            return

        async with self._lock:
            if self.state == CircuitState.HALF_OPEN:
                self.probe_in_flight = False

    def _open(self) -> None:
        self.state = CircuitState.OPEN
        self.opened_at = self.clock()
        self.probe_in_flight = False

    def _close(self) -> None:
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.opened_at = None
        self.probe_in_flight = False

    def _remaining_recovery_time(self) -> float:
        if self.opened_at is None:
            return 0.0

        elapsed = self.clock() - self.opened_at

        return max(
            0.0,
            self.policy.recovery_timeout - elapsed,
        )
