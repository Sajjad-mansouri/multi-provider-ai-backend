from typing import Annotated

from fastapi import Depends

from multi_provider_ai_backend.dependencies.repositories import (
    UsageRepositoryDep,
)
from multi_provider_ai_backend.services.usage import UsageService


def get_usage_service(
    repository: UsageRepositoryDep,
) -> UsageService:
    return UsageService(repository=repository)


UsageServiceDep = Annotated[
    UsageService,
    Depends(get_usage_service),
]
