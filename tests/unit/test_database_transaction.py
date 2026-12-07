from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from multi_provider_ai_backend.db.transaction import database_transaction


@pytest.mark.asyncio
async def test_database_transaction_yields_session() -> None:
    session = MagicMock(spec=AsyncSession)
    transaction_context = MagicMock()
    transaction_context.__aenter__ = AsyncMock(return_value=None)
    transaction_context.__aexit__ = AsyncMock(return_value=False)

    session.begin.return_value = transaction_context

    async with database_transaction(session) as yielded_session:
        assert yielded_session is session

    session.begin.assert_called_once_with()
    transaction_context.__aenter__.assert_awaited_once_with()
    transaction_context.__aexit__.assert_awaited_once_with(
        None,
        None,
        None,
    )


@pytest.mark.asyncio
async def test_database_transaction_propagates_exception() -> None:
    session = MagicMock(spec=AsyncSession)
    transaction_context = MagicMock()
    transaction_context.__aenter__ = AsyncMock(return_value=None)
    transaction_context.__aexit__ = AsyncMock(return_value=False)

    session.begin.return_value = transaction_context

    error = ValueError("Database operation failed")

    with pytest.raises(ValueError, match="Database operation failed"):
        async with database_transaction(session):
            raise error

    transaction_context.__aexit__.assert_awaited_once()

    exception_args = transaction_context.__aexit__.await_args.args

    assert exception_args[0] is ValueError
    assert exception_args[1] is error
    assert exception_args[2] is not None
