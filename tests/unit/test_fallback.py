import pytest

from multi_provider_ai_backend.core.exceptions import (
    CircuitBreakerOpenException,
    ProviderAPIException,
)
from multi_provider_ai_backend.resilience.fallback import (
    ProviderFallbackExecutor,
)


@pytest.mark.asyncio
async def test_fallback_uses_secondary_provider_after_retryable_error():
    executor = ProviderFallbackExecutor(enabled=True)
    calls = []

    async def operation(provider: str) -> str:
        calls.append(provider)

        if provider == "gemini":
            raise ProviderAPIException(
                provider="gemini",
                retryable=True,
            )

        return "fallback response"

    result = await executor.execute(
        primary_provider="gemini",
        fallback_provider="coarena",
        operation=operation,
    )

    assert result == "fallback response"
    assert calls == ["gemini", "coarena"]


@pytest.mark.asyncio
async def test_fallback_uses_secondary_provider_when_circuit_is_open():
    executor = ProviderFallbackExecutor(enabled=True)
    calls = []

    async def operation(provider: str) -> str:
        calls.append(provider)

        if provider == "gemini":
            raise CircuitBreakerOpenException(
                provider="gemini",
                retry_after_seconds=10.0,
            )

        return "fallback response"

    result = await executor.execute(
        primary_provider="gemini",
        fallback_provider="coarena",
        operation=operation,
    )

    assert result == "fallback response"
    assert calls == ["gemini", "coarena"]


@pytest.mark.asyncio
async def test_fallback_does_not_run_for_non_retryable_error():
    executor = ProviderFallbackExecutor(enabled=True)
    calls = []

    async def operation(provider: str) -> str:
        calls.append(provider)

        raise ProviderAPIException(
            provider=provider,
            retryable=False,
        )

    with pytest.raises(ProviderAPIException):
        await executor.execute(
            primary_provider="gemini",
            fallback_provider="coarena",
            operation=operation,
        )

    assert calls == ["gemini"]


@pytest.mark.asyncio
async def test_fallback_does_not_run_when_disabled():
    executor = ProviderFallbackExecutor(enabled=False)
    calls = []

    async def operation(provider: str) -> str:
        calls.append(provider)

        raise ProviderAPIException(
            provider=provider,
            retryable=True,
        )

    with pytest.raises(ProviderAPIException):
        await executor.execute(
            primary_provider="gemini",
            fallback_provider="coarena",
            operation=operation,
        )

    assert calls == ["gemini"]


@pytest.mark.asyncio
async def test_fallback_does_not_run_without_secondary_provider():
    executor = ProviderFallbackExecutor(enabled=True)
    calls = []

    async def operation(provider: str) -> str:
        calls.append(provider)

        raise ProviderAPIException(
            provider=provider,
            retryable=True,
        )

    with pytest.raises(ProviderAPIException):
        await executor.execute(
            primary_provider="gemini",
            fallback_provider=None,
            operation=operation,
        )

    assert calls == ["gemini"]


@pytest.mark.asyncio
async def test_fallback_error_is_propagated():
    executor = ProviderFallbackExecutor(enabled=True)
    calls = []

    async def operation(provider: str) -> str:
        calls.append(provider)

        raise ProviderAPIException(
            provider=provider,
            retryable=True,
        )

    with pytest.raises(ProviderAPIException) as exc_info:
        await executor.execute(
            primary_provider="gemini",
            fallback_provider="coarena",
            operation=operation,
        )

    assert exc_info.value.provider == "coarena"
    assert calls == ["gemini", "coarena"]
