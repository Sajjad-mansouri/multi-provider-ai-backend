from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from multi_provider_ai_backend.db.transaction import database_transaction
from multi_provider_ai_backend.models import UsageRecord
from multi_provider_ai_backend.repositories.usage import UsageRepository


async def test_transaction_commits_changes(
    db_session: AsyncSession,
) -> None:
    repository = UsageRepository(db_session)

    async with database_transaction(db_session):
        await repository.create(
            request_id="transaction-commit-001",
            provider="gemini",
            model="gemini-2.5-flash",
            input_tokens=100,
            output_tokens=50,
            total_tokens=150,
            cached_input_tokens=None,
            estimated_cost=None,
            status="succeeded",
        )

    result = await db_session.execute(
        select(UsageRecord).where(
            UsageRecord.request_id == "transaction-commit-001",
        ),
    )

    record = result.scalar_one_or_none()

    assert record is not None
    assert record.total_tokens == 150


async def test_transaction_rolls_back_changes_on_exception(
    db_session: AsyncSession,
) -> None:
    repository = UsageRepository(db_session)

    try:
        async with database_transaction(db_session):
            await repository.create(
                request_id="transaction-rollback-001",
                provider="gemini",
                model="gemini-2.5-flash",
                input_tokens=100,
                output_tokens=50,
                total_tokens=150,
                cached_input_tokens=None,
                estimated_cost=None,
                status="succeeded",
            )

            raise RuntimeError("Simulated transaction failure")

    except RuntimeError as exc:
        assert str(exc) == "Simulated transaction failure"

    result = await db_session.execute(
        select(UsageRecord).where(
            UsageRecord.request_id == "transaction-rollback-001",
        ),
    )

    record = result.scalar_one_or_none()

    assert record is None
