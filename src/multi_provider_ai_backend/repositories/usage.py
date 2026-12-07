from decimal import Decimal

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from multi_provider_ai_backend.models import UsageRecord


class UsageRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(
        self,
        *,
        request_id: str,
        provider: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        total_tokens: int,
        cached_input_tokens: int | None,
        estimated_cost: Decimal | None,
        status: str,
    ) -> UsageRecord:
        record = UsageRecord(
            request_id=request_id,
            provider=provider,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            cached_input_tokens=cached_input_tokens,
            estimated_cost=estimated_cost,
            status=status,
        )

        self.session.add(record)
        await self.session.flush()

        return record

    async def get_by_request_id(
        self,
        request_id: str,
    ) -> UsageRecord | None:
        statement = select(UsageRecord).where(UsageRecord.request_id == request_id)

        result = await self.session.execute(statement)

        return result.scalar_one_or_none()

    async def get_by_id(
        self,
        record_id: int,
    ) -> UsageRecord | None:
        statement = select(UsageRecord).where(UsageRecord.id == record_id)

        result = await self.session.execute(statement)

        return result.scalar_one_or_none()
