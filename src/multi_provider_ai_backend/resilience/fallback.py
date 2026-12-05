from collections.abc import Awaitable, Callable
from typing import TypeVar

from multi_provider_ai_backend.core.exceptions import (
    CircuitBreakerOpenException,
    ProviderAPIException,
)

T = TypeVar("T")

ProviderOperation = Callable[[str], Awaitable[T]]


class ProviderFallbackExecutor:
    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled

    async def execute(
        self,
        primary_provider: str,
        fallback_provider: str | None,
        operation: ProviderOperation[T],
    ) -> T:
        try:
            return await operation(primary_provider)

        except CircuitBreakerOpenException:
            if not self.enabled or fallback_provider is None:
                raise

        except ProviderAPIException as exc:
            if not self.enabled or fallback_provider is None or not exc.retryable:
                raise

        return await operation(fallback_provider)
