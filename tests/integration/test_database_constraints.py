from decimal import Decimal

import pytest
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from multi_provider_ai_backend.repositories.usage import UsageRepository


async def test_duplicate_request_id_violates_unique_constraint(
    db_session: AsyncSession,
) -> None:
    repository = UsageRepository(db_session)

    async with db_session.begin():
        await repository.create(
            request_id="duplicate-request-001",
            provider="gemini",
            model="gemini-2.5-flash",
            input_tokens=10,
            output_tokens=5,
            total_tokens=15,
            cached_input_tokens=None,
            estimated_cost=None,
            status="succeeded",
        )

    with pytest.raises(IntegrityError):
        async with db_session.begin():
            await repository.create(
                request_id="duplicate-request-001",
                provider="coarena",
                model="coarena-test-model",
                input_tokens=20,
                output_tokens=10,
                total_tokens=30,
                cached_input_tokens=None,
                estimated_cost=None,
                status="succeeded",
            )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("input_tokens", -1),
        ("output_tokens", -1),
        ("total_tokens", -1),
        ("cached_input_tokens", -1),
        ("estimated_cost", Decimal("-0.0001")),
    ],
)
async def test_negative_usage_values_violate_check_constraints(
    db_session: AsyncSession,
    field: str,
    value: int | Decimal,
) -> None:
    repository = UsageRepository(db_session)

    values: dict[str, object] = {
        "request_id": f"negative-{field}-001",
        "provider": "gemini",
        "model": "gemini-2.5-flash",
        "input_tokens": 10,
        "output_tokens": 5,
        "total_tokens": 15,
        "cached_input_tokens": None,
        "estimated_cost": None,
        "status": "succeeded",
    }
    values[field] = value

    with pytest.raises(IntegrityError):
        await repository.create(**values)  # type: ignore[arg-type]


async def test_invalid_status_violates_check_constraint(
    db_session: AsyncSession,
) -> None:
    repository = UsageRepository(db_session)

    with pytest.raises(IntegrityError):
        await repository.create(
            request_id="invalid-status-001",
            provider="gemini",
            model="gemini-2.5-flash",
            input_tokens=10,
            output_tokens=5,
            total_tokens=15,
            cached_input_tokens=None,
            estimated_cost=None,
            status="pending",
        )
