import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from math import isfinite
from typing import TypeVar

from multi_provider_ai_backend.core.exceptions import ProviderAPIException

T = TypeVar("T")

SleepFunction = Callable[[float], Awaitable[None]]
AsyncOperation = Callable[[], Awaitable[T]]


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    max_attempts: int = 3
    base_delay: float = 0.5
    max_delay: float = 8.0
    exponential_base: float = 2.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1.")

        if not isfinite(self.base_delay) or self.base_delay < 0:
            raise ValueError("base_delay must be a finite non-negative number.")

        if not isfinite(self.max_delay) or self.max_delay < 0:
            raise ValueError("max_delay must be a finite non-negative number.")

        if not isfinite(self.exponential_base) or self.exponential_base < 1:
            raise ValueError("exponential_base must be a finite number greater than or equal to 1.")


class RetryExecutor:
    def __init__(
        self,
        policy: RetryPolicy | None = None,
        sleep: SleepFunction = asyncio.sleep,
    ) -> None:
        self.policy = policy or RetryPolicy()
        self.sleep = sleep

    async def execute(self, operation: AsyncOperation[T]) -> T:
        for attempt in range(1, self.policy.max_attempts + 1):
            try:
                return await operation()

            except ProviderAPIException as exc:
                if not exc.retryable or attempt == self.policy.max_attempts:
                    raise

                delay = self._calculate_delay(
                    attempt=attempt,
                    retry_after=exc.retry_after,
                )

                await self.sleep(delay)

        raise RuntimeError("Retry execution reached an unexpected state.")

    def _calculate_delay(
        self,
        attempt: int,
        retry_after: str | None = None,
    ) -> float:
        if retry_after is not None:
            retry_after_delay = self._parse_retry_after(retry_after)

            if retry_after_delay is not None:
                return min(retry_after_delay, self.policy.max_delay)

        delay = self.policy.base_delay * (self.policy.exponential_base ** (attempt - 1))

        return min(delay, self.policy.max_delay)

    @staticmethod
    def _parse_retry_after(value: str) -> float | None:
        try:
            seconds = float(value)

            if isfinite(seconds):
                return max(0.0, seconds)

            return None

        except ValueError:
            pass

        try:
            retry_datetime = parsedate_to_datetime(value)

            if retry_datetime.tzinfo is None:
                retry_datetime = retry_datetime.replace(tzinfo=UTC)

            current_datetime = datetime.now(UTC)

            return max(
                0.0,
                (retry_datetime - current_datetime).total_seconds(),
            )

        except (TypeError, ValueError, OverflowError):
            return None
