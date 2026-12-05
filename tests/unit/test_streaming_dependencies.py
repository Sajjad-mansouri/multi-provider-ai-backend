from unittest.mock import Mock

from multi_provider_ai_backend.dependencies.streaming import (
    get_streaming_service,
)
from multi_provider_ai_backend.prompts.builder import PromptBuilder
from multi_provider_ai_backend.providers.factory import ProviderFactory
from multi_provider_ai_backend.services.streaming import StreamingService


def test_get_streaming_service_creates_service() -> None:
    provider_factory = Mock(spec=ProviderFactory)

    service = get_streaming_service(
        provider_factory=provider_factory,
    )

    assert isinstance(service, StreamingService)
    assert service.provider_factory is provider_factory
    assert isinstance(service.prompt_builder, PromptBuilder)


def test_get_streaming_service_creates_prompt_builder() -> None:
    provider_factory = Mock(spec=ProviderFactory)

    first_service = get_streaming_service(
        provider_factory=provider_factory,
    )

    second_service = get_streaming_service(
        provider_factory=provider_factory,
    )

    assert first_service.prompt_builder is not second_service.prompt_builder
