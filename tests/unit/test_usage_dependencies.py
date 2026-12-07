from unittest.mock import Mock

from multi_provider_ai_backend.dependencies.usage import (
    get_usage_service,
)
from multi_provider_ai_backend.repositories.usage import UsageRepository
from multi_provider_ai_backend.services.usage import UsageService


def test_get_usage_service_returns_usage_service() -> None:
    repository = Mock(spec=UsageRepository)

    service = get_usage_service(repository)

    assert isinstance(service, UsageService)


def test_get_usage_service_uses_provided_repository() -> None:
    repository = Mock(spec=UsageRepository)

    service = get_usage_service(repository)

    assert service.repository is repository
