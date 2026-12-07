import logging
from contextlib import asynccontextmanager
from decimal import Decimal
from unittest.mock import AsyncMock, Mock

import pytest

from multi_provider_ai_backend.services.usage import UsageService


@pytest.fixture
def repository() -> Mock:
    mock = Mock()
    mock.create = AsyncMock()

    session = Mock()

    @asynccontextmanager
    async def transaction():
        yield session

    session.begin.return_value = transaction()
    mock.session = session

    return mock


@pytest.fixture
def usage_service(repository: Mock) -> UsageService:
    return UsageService(repository=repository)


@pytest.mark.asyncio
async def test_record_usage_delegates_to_repository(
    usage_service: UsageService,
    repository: Mock,
) -> None:
    await usage_service.record_usage(
        request_id="req-123",
        provider="openai",
        model="gpt-4.1",
        input_tokens=100,
        output_tokens=50,
        total_tokens=150,
        cached_input_tokens=20,
        estimated_cost=Decimal("0.00150000"),
    )

    repository.session.begin.assert_called_once_with()

    repository.create.assert_awaited_once_with(
        request_id="req-123",
        provider="openai",
        model="gpt-4.1",
        input_tokens=100,
        output_tokens=50,
        total_tokens=150,
        cached_input_tokens=20,
        estimated_cost=Decimal("0.00150000"),
        status="succeeded",
    )


@pytest.mark.asyncio
async def test_record_usage_supports_unknown_cost(
    usage_service: UsageService,
    repository: Mock,
) -> None:
    await usage_service.record_usage(
        request_id="req-456",
        provider="openai",
        model="gpt-4.1",
        input_tokens=100,
        output_tokens=50,
        total_tokens=150,
        cached_input_tokens=None,
        estimated_cost=None,
    )

    repository.create.assert_awaited_once_with(
        request_id="req-456",
        provider="openai",
        model="gpt-4.1",
        input_tokens=100,
        output_tokens=50,
        total_tokens=150,
        cached_input_tokens=None,
        estimated_cost=None,
        status="succeeded",
    )


@pytest.mark.asyncio
async def test_record_usage_propagates_repository_errors(
    usage_service: UsageService,
    repository: Mock,
) -> None:
    repository.create.side_effect = RuntimeError("Database error")

    with pytest.raises(RuntimeError, match="Database error"):
        await usage_service.record_usage(
            request_id="req-789",
            provider="openai",
            model="gpt-4.1",
            input_tokens=100,
            output_tokens=50,
            total_tokens=150,
            cached_input_tokens=None,
            estimated_cost=None,
        )


@pytest.mark.asyncio
async def test_record_usage_best_effort_returns_true_on_success(
    usage_service: UsageService,
) -> None:
    result = await usage_service.record_usage_best_effort(
        request_id="req-123",
        provider="openai",
        model="gpt-4.1",
        input_tokens=100,
        output_tokens=50,
        total_tokens=150,
        cached_input_tokens=None,
        estimated_cost=None,
    )

    assert result is True


@pytest.mark.asyncio
async def test_record_usage_best_effort_returns_false_on_failure(
    usage_service: UsageService,
    repository: Mock,
) -> None:
    repository.create.side_effect = RuntimeError("Database unavailable")

    result = await usage_service.record_usage_best_effort(
        request_id="req-456",
        provider="openai",
        model="gpt-4.1",
        input_tokens=100,
        output_tokens=50,
        total_tokens=150,
        cached_input_tokens=None,
        estimated_cost=None,
    )

    assert result is False


@pytest.mark.asyncio
async def test_record_usage_best_effort_does_not_log_exception_details(
    usage_service: UsageService,
    repository: Mock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    sensitive_value = "database-password-secret"

    repository.create.side_effect = RuntimeError(sensitive_value)

    with caplog.at_level(
        logging.ERROR,
        logger="multi_provider_ai_backend.services.usage",
    ):
        result = await usage_service.record_usage_best_effort(
            request_id="req-sensitive-123",
            provider="openai",
            model="gpt-4.1",
            input_tokens=100,
            output_tokens=50,
            total_tokens=150,
            cached_input_tokens=None,
            estimated_cost=None,
        )

    assert result is False
    assert sensitive_value not in caplog.text

    error_records = [
        record
        for record in caplog.records
        if record.name == "multi_provider_ai_backend.services.usage"
    ]

    assert len(error_records) == 1

    record = error_records[0]

    assert record.request_id == "req-sensitive-123"
    assert record.error_type == "RuntimeError"
    assert record.exc_info is None
