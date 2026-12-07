from unittest.mock import MagicMock

from sqlalchemy.ext.asyncio import AsyncSession

from multi_provider_ai_backend.dependencies.repositories import (
    get_usage_repository,
)
from multi_provider_ai_backend.repositories.usage import UsageRepository


def test_get_usage_repository_returns_usage_repository() -> None:
    session = MagicMock(spec=AsyncSession)

    repository = get_usage_repository(session)

    assert isinstance(repository, UsageRepository)


def test_get_usage_repository_uses_provided_session() -> None:
    session = MagicMock(spec=AsyncSession)

    repository = get_usage_repository(session)

    assert repository.session is session
