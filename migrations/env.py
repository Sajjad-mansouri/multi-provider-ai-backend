import asyncio
from logging.config import fileConfig

from alembic import context
from sqlalchemy import pool, text
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config

import multi_provider_ai_backend.models  # noqa: F401
from multi_provider_ai_backend.core.config import get_settings
from multi_provider_ai_backend.db.base import Base

MIGRATION_LOCK_NAMESPACE = 74123
MIGRATION_LOCK_ID = 1

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

settings = get_settings()

database_url = settings.database_url.get_secret_value()

config.set_main_option(
    "sqlalchemy.url",
    database_url.replace("%", "%%"),
)

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    context.configure(
        url=database_url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )

    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        compare_type=True,
    )

    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    connectable = async_engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    try:
        async with connectable.connect() as connection:
            lock_acquired = await connection.scalar(
                text("SELECT pg_try_advisory_lock(:namespace, :lock_id)"),
                {
                    "namespace": MIGRATION_LOCK_NAMESPACE,
                    "lock_id": MIGRATION_LOCK_ID,
                },
            )

            await connection.commit()

            if not lock_acquired:
                raise RuntimeError("Another database migration is already running.")

            try:
                await connection.run_sync(do_run_migrations)
            finally:
                # Clear any failed or unfinished transaction.
                await connection.rollback()

                # Release the session-level advisory lock.
                await connection.execute(
                    text("SELECT pg_advisory_unlock(:namespace, :lock_id)"),
                    {
                        "namespace": MIGRATION_LOCK_NAMESPACE,
                        "lock_id": MIGRATION_LOCK_ID,
                    },
                )

                await connection.commit()

    finally:
        await connectable.dispose()


def run_migrations_online() -> None:
    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
