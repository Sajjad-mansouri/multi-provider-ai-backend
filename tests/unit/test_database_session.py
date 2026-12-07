from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, Mock

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from multi_provider_ai_backend.core.container import ApplicationContainer
from multi_provider_ai_backend.db.session import get_database_session


@pytest.mark.asyncio
async def test_database_session_yields_and_closes_session() -> None:
    session = Mock(spec=AsyncSession)
    session.close = AsyncMock()

    session_context = Mock()
    session_context.__aenter__ = AsyncMock(return_value=session)
    session_context.__aexit__ = AsyncMock(return_value=None)

    session_factory = Mock(return_value=session_context)

    container = Mock(spec=ApplicationContainer)
    container.session_factory = session_factory

    generator: AsyncIterator[AsyncSession] = get_database_session(container)

    yielded_session = await anext(generator)

    assert yielded_session is session
    session_factory.assert_called_once_with()

    await generator.aclose()

    session_context.__aenter__.assert_awaited_once()
    session_context.__aexit__.assert_awaited_once()
    session.close.assert_not_awaited()
