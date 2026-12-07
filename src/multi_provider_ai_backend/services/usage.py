import logging
from decimal import Decimal

from multi_provider_ai_backend.db.transaction import database_transaction
from multi_provider_ai_backend.repositories.usage import UsageRepository

logger = logging.getLogger(__name__)


class UsageService:
    def __init__(
        self,
        repository: UsageRepository,
    ) -> None:
        self.repository = repository

    async def record_usage(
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
        status: str = "succeeded",
    ) -> None:
        async with database_transaction(self.repository.session):
            await self.repository.create(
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

    async def record_usage_best_effort(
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
        status: str = "succeeded",
    ) -> bool:
        try:
            await self.record_usage(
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
        except Exception as exc:
            logger.error(
                "Failed to persist usage record.",
                extra={
                    "request_id": request_id,
                    "error_type": type(exc).__name__,
                },
            )
            return False

        return True
