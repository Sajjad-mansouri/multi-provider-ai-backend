import asyncio
from collections.abc import Callable

import pytest

from multi_provider_ai_backend.core.exceptions import (
    CircuitBreakerOpenException,
    ProviderAPIException,
)
from multi_provider_ai_backend.resilience.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerPolicy,
    CircuitState,
)

Clock = Callable[[], float]


class FakeClock:
    def __init__(self) -> None:
        self.current_time = 0.0

    def __call__(self) -> float:
        return self.current_time

    def advance(self, seconds: float) -> None:
        self.current_time += seconds


def create_provider_error(
    retryable: bool = True,
) -> ProviderAPIException:
    return ProviderAPIException(
        provider="gemini",
        retryable=retryable,
    )


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def breaker(clock: FakeClock) -> CircuitBreaker:
    return CircuitBreaker(
        provider="gemini",
        policy=CircuitBreakerPolicy(
            failure_threshold=3,
            recovery_timeout=10.0,
        ),
        clock=clock,
    )


@pytest.mark.asyncio
async def test_circuit_breaker_starts_closed(
    breaker: CircuitBreaker,
) -> None:
    assert breaker.state == CircuitState.CLOSED
    assert breaker.failure_count == 0


@pytest.mark.asyncio
async def test_successful_operation_keeps_circuit_closed(
    breaker: CircuitBreaker,
) -> None:
    result = await breaker.execute(lambda: return_value("success"))

    assert result == "success"
    assert breaker.state == CircuitState.CLOSED
    assert breaker.failure_count == 0


@pytest.mark.asyncio
async def test_retryable_failures_open_circuit(
    breaker: CircuitBreaker,
) -> None:
    for _ in range(3):
        with pytest.raises(ProviderAPIException):
            await breaker.execute(lambda: raise_provider_error())

    assert breaker.state == CircuitState.OPEN
    assert breaker.failure_count == 3


@pytest.mark.asyncio
async def test_non_retryable_failure_does_not_increment_count(
    breaker: CircuitBreaker,
) -> None:
    with pytest.raises(ProviderAPIException):
        await breaker.execute(lambda: raise_provider_error(retryable=False))

    assert breaker.state == CircuitState.CLOSED
    assert breaker.failure_count == 0


@pytest.mark.asyncio
async def test_open_circuit_rejects_new_operations(
    breaker: CircuitBreaker,
) -> None:
    for _ in range(3):
        with pytest.raises(ProviderAPIException):
            await breaker.execute(lambda: raise_provider_error())

    operation_called = False

    async def operation() -> str:
        nonlocal operation_called
        operation_called = True
        return "success"

    with pytest.raises(CircuitBreakerOpenException):
        await breaker.execute(operation)

    assert operation_called is False


@pytest.mark.asyncio
async def test_open_circuit_enters_half_open_after_recovery(
    breaker: CircuitBreaker,
    clock: FakeClock,
) -> None:
    for _ in range(3):
        with pytest.raises(ProviderAPIException):
            await breaker.execute(lambda: raise_provider_error())

    clock.advance(10.0)

    result = await breaker.execute(lambda: return_value("recovered"))

    assert result == "recovered"
    assert breaker.state == CircuitState.CLOSED
    assert breaker.failure_count == 0


@pytest.mark.asyncio
async def test_failed_probe_reopens_circuit(
    breaker: CircuitBreaker,
    clock: FakeClock,
) -> None:
    for _ in range(3):
        with pytest.raises(ProviderAPIException):
            await breaker.execute(lambda: raise_provider_error())

    clock.advance(10.0)

    with pytest.raises(ProviderAPIException):
        await breaker.execute(lambda: raise_provider_error())

    assert breaker.state == CircuitState.OPEN
    assert breaker.probe_in_flight is False


@pytest.mark.asyncio
async def test_only_one_probe_is_allowed(
    breaker: CircuitBreaker,
    clock: FakeClock,
) -> None:
    for _ in range(3):
        with pytest.raises(ProviderAPIException):
            await breaker.execute(lambda: raise_provider_error())

    clock.advance(10.0)

    operation_started = asyncio.Event()
    release_operation = asyncio.Event()

    async def slow_operation() -> str:
        operation_started.set()
        await release_operation.wait()
        return "success"

    first_task = asyncio.create_task(breaker.execute(slow_operation))

    await operation_started.wait()

    with pytest.raises(CircuitBreakerOpenException):
        await breaker.execute(lambda: return_value("second"))

    release_operation.set()

    assert await first_task == "success"
    assert breaker.state == CircuitState.CLOSED


@pytest.mark.asyncio
async def test_success_resets_consecutive_failures(
    breaker: CircuitBreaker,
) -> None:
    for _ in range(2):
        with pytest.raises(ProviderAPIException):
            await breaker.execute(lambda: raise_provider_error())

    await breaker.execute(lambda: return_value("success"))

    assert breaker.failure_count == 0
    assert breaker.state == CircuitState.CLOSED


async def return_value(value: str) -> str:
    return value


async def raise_provider_error(
    retryable: bool = True,
) -> str:
    raise create_provider_error(retryable=retryable)
