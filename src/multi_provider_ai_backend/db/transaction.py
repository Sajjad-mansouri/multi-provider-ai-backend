from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import AsyncSession


@asynccontextmanager
async def database_transaction(
    session: AsyncSession,
) -> AsyncIterator[AsyncSession]:
    async with session.begin():
        yield session
