from typing import Annotated

from fastapi import Depends

from multi_provider_ai_backend.db.session import DatabaseSessionDep
from multi_provider_ai_backend.repositories.usage import UsageRepository


def get_usage_repository(
    session: DatabaseSessionDep,
) -> UsageRepository:
    return UsageRepository(session)


UsageRepositoryDep = Annotated[
    UsageRepository,
    Depends(get_usage_repository),
]
