import pytest

from multi_provider_ai_backend.core.exceptions import ProviderAPIException
from multi_provider_ai_backend.resilience.retry import RetryExecutor, RetryPolicy


@pytest.mark.asyncio
async def test_retry_executor_returns_result_on_first_attempt() -> None:
    attempts = 0
    delays: list[float] = []

    async def operation() -> str:
        nonlocal attempts
        attempts += 1
        return "success"

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)

    executor = RetryExecutor(
        policy=RetryPolicy(max_attempts=3),
        sleep=fake_sleep,
    )

    result = await executor.execute(operation)

    assert result == "success"
    assert attempts == 1
    assert delays == []


@pytest.mark.asyncio
async def test_retry_executor_retries_retryable_error() -> None:
    attempts = 0
    delays: list[float] = []

    async def operation() -> str:
        nonlocal attempts
        attempts += 1

        if attempts < 3:
            raise ProviderAPIException(
                provider="coarena",
                provider_status_code=503,
            )

        return "success"

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)

    executor = RetryExecutor(
        policy=RetryPolicy(
            max_attempts=3,
            base_delay=0.5,
            max_delay=8.0,
        ),
        sleep=fake_sleep,
    )

    result = await executor.execute(operation)

    assert result == "success"
    assert attempts == 3
    assert delays == [0.5, 1.0]


@pytest.mark.asyncio
async def test_retry_executor_does_not_retry_non_retryable_error() -> None:
    attempts = 0
    delays: list[float] = []

    async def operation() -> str:
        nonlocal attempts
        attempts += 1

        raise ProviderAPIException(
            provider="coarena",
            provider_status_code=401,
        )

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)

    executor = RetryExecutor(
        policy=RetryPolicy(max_attempts=3),
        sleep=fake_sleep,
    )

    with pytest.raises(ProviderAPIException) as exc_info:
        await executor.execute(operation)

    assert exc_info.value.provider_status_code == 401
    assert exc_info.value.retryable is False
    assert attempts == 1
    assert delays == []


@pytest.mark.asyncio
async def test_retry_executor_raises_after_max_attempts() -> None:
    attempts = 0
    delays: list[float] = []

    async def operation() -> str:
        nonlocal attempts
        attempts += 1

        raise ProviderAPIException(
            provider="gemini",
            provider_status_code=503,
        )

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)

    executor = RetryExecutor(
        policy=RetryPolicy(
            max_attempts=3,
            base_delay=0.5,
        ),
        sleep=fake_sleep,
    )

    with pytest.raises(ProviderAPIException):
        await executor.execute(operation)

    assert attempts == 3
    assert delays == [0.5, 1.0]


@pytest.mark.asyncio
async def test_retry_executor_respects_retry_after_seconds() -> None:
    attempts = 0
    delays: list[float] = []

    async def operation() -> str:
        nonlocal attempts
        attempts += 1

        if attempts == 1:
            raise ProviderAPIException(
                provider="coarena",
                provider_status_code=429,
                retry_after="3",
            )

        return "success"

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)

    executor = RetryExecutor(
        policy=RetryPolicy(
            max_attempts=2,
            base_delay=0.5,
            max_delay=8.0,
        ),
        sleep=fake_sleep,
    )

    result = await executor.execute(operation)

    assert result == "success"
    assert attempts == 2
    assert delays == [3.0]


@pytest.mark.asyncio
async def test_retry_executor_caps_retry_after_delay() -> None:
    attempts = 0
    delays: list[float] = []

    async def operation() -> str:
        nonlocal attempts
        attempts += 1

        if attempts == 1:
            raise ProviderAPIException(
                provider="coarena",
                provider_status_code=429,
                retry_after="30",
            )

        return "success"

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)

    executor = RetryExecutor(
        policy=RetryPolicy(
            max_attempts=2,
            max_delay=5.0,
        ),
        sleep=fake_sleep,
    )

    result = await executor.execute(operation)

    assert result == "success"
    assert delays == [5.0]


def test_retry_policy_rejects_invalid_max_attempts() -> None:
    with pytest.raises(ValueError):
        RetryPolicy(max_attempts=0)


@pytest.mark.parametrize(
    "base_delay",
    [-1.0, float("inf"), float("nan")],
)
def test_retry_policy_rejects_invalid_base_delay(base_delay: float) -> None:
    with pytest.raises(ValueError):
        RetryPolicy(base_delay=base_delay)


@pytest.mark.parametrize(
    "max_delay",
    [-1.0, float("inf"), float("nan")],
)
def test_retry_policy_rejects_invalid_max_delay(max_delay: float) -> None:
    with pytest.raises(ValueError):
        RetryPolicy(max_delay=max_delay)


@pytest.mark.parametrize(
    "exponential_base",
    [0.5, float("inf"), float("nan")],
)
def test_retry_policy_rejects_invalid_exponential_base(
    exponential_base: float,
) -> None:
    with pytest.raises(ValueError):
        RetryPolicy(exponential_base=exponential_base)
