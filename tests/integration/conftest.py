import os
from collections.abc import AsyncIterator

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine

from multi_provider_ai_backend.db.base import Base


@pytest.fixture
def test_database_url() -> str:
    database_url = os.getenv("TEST_DATABASE_URL")

    if not database_url:
        pytest.fail("TEST_DATABASE_URL is not set. Provide a PostgreSQL test database URL.")

    if not database_url.startswith("postgresql+asyncpg://"):
        pytest.fail("TEST_DATABASE_URL must use the postgresql+asyncpg driver.")

    return database_url


@pytest_asyncio.fixture
async def database_engine(
    test_database_url: str,
) -> AsyncIterator[AsyncEngine]:
    engine = create_async_engine(
        test_database_url,
        pool_pre_ping=True,
    )

    schema_created = False

    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)

        schema_created = True

        yield engine

    finally:
        if schema_created:
            async with engine.begin() as connection:
                await connection.run_sync(Base.metadata.drop_all)

        await engine.dispose()


@pytest_asyncio.fixture
async def db_session(
    database_engine: AsyncEngine,
) -> AsyncIterator[AsyncSession]:
    async with database_engine.connect() as connection:
        outer_transaction = await connection.begin()

        session = AsyncSession(
            bind=connection,
            expire_on_commit=False,
            autoflush=False,
            join_transaction_mode="create_savepoint",
        )

        try:
            yield session

        finally:
            await session.close()

            if outer_transaction.is_active:
                await outer_transaction.rollback()
