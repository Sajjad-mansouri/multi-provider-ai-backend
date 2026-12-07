from decimal import Decimal
from unittest.mock import AsyncMock, Mock

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from multi_provider_ai_backend.models import UsageRecord
from multi_provider_ai_backend.repositories.usage import UsageRepository


@pytest.fixture
def session() -> Mock:
    mock_session = Mock(spec=AsyncSession)
    mock_session.add = Mock()
    mock_session.flush = AsyncMock()
    mock_session.execute = AsyncMock()
    mock_session.commit = AsyncMock()

    return mock_session


@pytest.fixture
def repository(session: Mock) -> UsageRepository:
    return UsageRepository(session)


@pytest.mark.asyncio
async def test_create_adds_usage_record_and_flushes(
    repository: UsageRepository,
    session: Mock,
) -> None:
    record = await repository.create(
        request_id="req-123",
        provider="openai",
        model="gpt-4.1",
        input_tokens=100,
        output_tokens=50,
        total_tokens=150,
        estimated_cost=Decimal("0.00150000"),
        status="succeeded",
        cached_input_tokens=20,
    )

    assert isinstance(record, UsageRecord)
    assert record.request_id == "req-123"
    assert record.provider == "openai"
    assert record.model == "gpt-4.1"
    assert record.input_tokens == 100
    assert record.output_tokens == 50
    assert record.total_tokens == 150
    assert record.estimated_cost == Decimal("0.00150000")
    assert record.status == "succeeded"
    assert record.cached_input_tokens == 20
    session.add.assert_called_once_with(record)
    session.flush.assert_awaited_once()
    session.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_get_by_request_id_returns_record(
    repository: UsageRepository,
    session: Mock,
) -> None:
    record = UsageRecord(
        request_id="req-123",
        provider="openai",
        model="gpt-4.1",
        input_tokens=100,
        output_tokens=50,
        total_tokens=150,
        estimated_cost=Decimal("0.00150000"),
        status="succeeded",
    )

    result = Mock()
    result.scalar_one_or_none.return_value = record
    session.execute.return_value = result

    returned_record = await repository.get_by_request_id("req-123")

    assert returned_record is record
    session.execute.assert_awaited_once()
    result.scalar_one_or_none.assert_called_once_with()


@pytest.mark.asyncio
async def test_get_by_request_id_returns_none_when_not_found(
    repository: UsageRepository,
    session: Mock,
) -> None:
    result = Mock()
    result.scalar_one_or_none.return_value = None
    session.execute.return_value = result

    returned_record = await repository.get_by_request_id("missing")

    assert returned_record is None
    session.execute.assert_awaited_once()


@pytest.mark.asyncio
async def test_get_by_id_returns_record(
    repository: UsageRepository,
    session: Mock,
) -> None:
    record = UsageRecord(
        request_id="req-123",
        provider="openai",
        model="gpt-4.1",
        input_tokens=100,
        output_tokens=50,
        total_tokens=150,
        estimated_cost=Decimal("0.00150000"),
        status="succeeded",
    )

    result = Mock()
    result.scalar_one_or_none.return_value = record
    session.execute.return_value = result

    returned_record = await repository.get_by_id(1)

    assert returned_record is record
    session.execute.assert_awaited_once()


@pytest.mark.asyncio
async def test_get_by_id_returns_none_when_not_found(
    repository: UsageRepository,
    session: Mock,
) -> None:
    result = Mock()
    result.scalar_one_or_none.return_value = None
    session.execute.return_value = result

    returned_record = await repository.get_by_id(999)

    assert returned_record is None
    session.execute.assert_awaited_once()


@pytest.mark.asyncio
async def test_get_by_request_id_filters_by_request_id(
    repository: UsageRepository,
    session: Mock,
) -> None:
    result = Mock()
    result.scalar_one_or_none.return_value = None
    session.execute.return_value = result

    await repository.get_by_request_id("req-123")

    query = session.execute.await_args.args[0]
    condition = query.whereclause

    assert condition.left.name == "request_id"
    assert condition.left.table.name == "usage_records"
    assert condition.right.value == "req-123"


@pytest.mark.asyncio
async def test_get_by_id_filters_by_primary_key(
    repository: UsageRepository,
    session: Mock,
) -> None:
    result = Mock()
    result.scalar_one_or_none.return_value = None
    session.execute.return_value = result

    await repository.get_by_id(42)

    query = session.execute.await_args.args[0]
    condition = query.whereclause

    assert condition.left.name == "id"
    assert condition.left.table.name == "usage_records"
    assert condition.right.value == 42


@pytest.mark.asyncio
async def test_create_supports_unknown_cached_tokens_and_cost(
    repository: UsageRepository,
) -> None:
    record = await repository.create(
        request_id="req-unknown-cost",
        provider="openai",
        model="gpt-4.1",
        input_tokens=100,
        output_tokens=50,
        total_tokens=150,
        cached_input_tokens=None,
        estimated_cost=None,
        status="succeeded",
    )

    assert record.cached_input_tokens is None
    assert record.estimated_cost is None
