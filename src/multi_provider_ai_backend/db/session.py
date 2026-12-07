from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from multi_provider_ai_backend.core.container import ApplicationContainer
from multi_provider_ai_backend.dependencies.container import get_container


async def get_database_session(
    container: Annotated[ApplicationContainer, Depends(get_container)],
) -> AsyncIterator[AsyncSession]:
    async with container.session_factory() as session:
        yield session


DatabaseSessionDep = Annotated[
    AsyncSession,
    Depends(get_database_session),
]
