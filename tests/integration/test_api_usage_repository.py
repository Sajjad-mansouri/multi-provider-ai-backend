from decimal import Decimal

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from multi_provider_ai_backend.repositories.usage import UsageRepository


@pytest.mark.asyncio
async def test_create_usage_record_persists_record(
    db_session: AsyncSession,
) -> None:
    repository = UsageRepository(db_session)

    record = await repository.create(
        request_id="integration-request-001",
        provider="gemini",
        model="gemini-2.5-flash",
        input_tokens=100,
        output_tokens=50,
        total_tokens=150,
        cached_input_tokens=20,
        estimated_cost=Decimal("0.00030000"),
        status="succeeded",
    )

    assert record.id is not None
    assert record.request_id == "integration-request-001"

    await db_session.refresh(record)

    assert record.provider == "gemini"
    assert record.model == "gemini-2.5-flash"
    assert record.input_tokens == 100
    assert record.output_tokens == 50
    assert record.total_tokens == 150
    assert record.cached_input_tokens == 20
    assert record.estimated_cost == Decimal("0.00030000")
    assert record.status == "succeeded"


@pytest.mark.asyncio
async def test_get_by_request_id_returns_persisted_record(
    db_session: AsyncSession,
) -> None:
    repository = UsageRepository(db_session)

    created_record = await repository.create(
        request_id="integration-request-002",
        provider="coarena",
        model="coarena-test-model",
        input_tokens=80,
        output_tokens=40,
        total_tokens=120,
        cached_input_tokens=None,
        estimated_cost=None,
        status="succeeded",
    )

    retrieved_record = await repository.get_by_request_id(
        "integration-request-002",
    )

    assert retrieved_record is not None
    assert retrieved_record.id == created_record.id
    assert retrieved_record.provider == "coarena"
    assert retrieved_record.cached_input_tokens is None
    assert retrieved_record.estimated_cost is None


@pytest.mark.asyncio
async def test_get_by_id_returns_persisted_record(
    db_session: AsyncSession,
) -> None:
    repository = UsageRepository(db_session)

    created_record = await repository.create(
        request_id="integration-request-003",
        provider="gemini",
        model="gemini-2.5-flash",
        input_tokens=10,
        output_tokens=5,
        total_tokens=15,
        cached_input_tokens=None,
        estimated_cost=Decimal("0.00010000"),
        status="succeeded",
    )

    retrieved_record = await repository.get_by_id(created_record.id)

    assert retrieved_record is not None
    assert retrieved_record.request_id == "integration-request-003"


@pytest.mark.asyncio
async def test_get_by_request_id_returns_none_when_record_does_not_exist(
    db_session: AsyncSession,
) -> None:
    repository = UsageRepository(db_session)

    result = await repository.get_by_request_id(
        "non-existent-request",
    )

    assert result is None


@pytest.mark.asyncio
async def test_get_by_id_returns_none_when_record_does_not_exist(
    db_session: AsyncSession,
) -> None:
    repository = UsageRepository(db_session)

    result = await repository.get_by_id(999999)

    assert result is None
