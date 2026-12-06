from unittest.mock import Mock

from multi_provider_ai_backend.dependencies.streaming import (
    get_streaming_service,
)
from multi_provider_ai_backend.prompts.builder import PromptBuilder
from multi_provider_ai_backend.providers.factory import ProviderFactory
from multi_provider_ai_backend.services.cost import CostCalculator
from multi_provider_ai_backend.services.streaming import StreamingService


def test_get_streaming_service_creates_service() -> None:
    provider_factory = Mock(spec=ProviderFactory)
    cost_calculator = Mock(spec=CostCalculator)

    service = get_streaming_service(
        provider_factory=provider_factory,
        cost_calculator=cost_calculator,
    )

    assert isinstance(service, StreamingService)
    assert service.provider_factory is provider_factory
    assert service.cost_calculator is cost_calculator
    assert isinstance(service.prompt_builder, PromptBuilder)


def test_get_streaming_service_creates_prompt_builder() -> None:
    provider_factory = Mock(spec=ProviderFactory)
    cost_calculator = Mock(spec=CostCalculator)

    first_service = get_streaming_service(
        provider_factory=provider_factory,
        cost_calculator=cost_calculator,
    )

    second_service = get_streaming_service(
        provider_factory=provider_factory,
        cost_calculator=cost_calculator,
    )

    assert first_service.prompt_builder is not second_service.prompt_builder
