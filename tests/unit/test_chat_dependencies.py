from types import SimpleNamespace
from unittest.mock import Mock

from multi_provider_ai_backend.dependencies.chat import get_chat_service
from multi_provider_ai_backend.prompts.builder import PromptBuilder
from multi_provider_ai_backend.providers.factory import ProviderFactory
from multi_provider_ai_backend.services.chat import ChatService
from multi_provider_ai_backend.services.cost import CostCalculator


def create_test_container() -> SimpleNamespace:
    tracing_manager = SimpleNamespace(
        get_tracer=Mock(return_value=None),
    )

    return SimpleNamespace(
        tracing=tracing_manager,
        metrics=Mock(),
    )


def test_get_chat_service_injects_dependencies() -> None:
    provider_factory = Mock(spec=ProviderFactory)
    provider_factory.settings = SimpleNamespace(
        provider_fallback_enabled=True,
    )

    circuit_breaker_registry = Mock()
    cost_calculator = Mock(spec=CostCalculator)
    container = create_test_container()

    service = get_chat_service(
        container=container,
        provider_factory=provider_factory,
        circuit_breaker_registry=circuit_breaker_registry,
        cost_calculator=cost_calculator,
    )

    assert isinstance(service, ChatService)
    assert service.provider_factory is provider_factory
    assert service.circuit_breaker_registry is circuit_breaker_registry
    assert service.cost_calculator is cost_calculator
    assert isinstance(service.prompt_builder, PromptBuilder)

    assert service.fallback_executor.enabled is True
    assert service.metrics is container.metrics

    container.tracing.get_tracer.assert_called_once_with(
        "multi_provider_ai_backend.services.chat",
    )


def test_get_chat_service_respects_disabled_fallback() -> None:
    provider_factory = Mock(spec=ProviderFactory)
    provider_factory.settings = SimpleNamespace(
        provider_fallback_enabled=False,
    )

    service = get_chat_service(
        container=create_test_container(),
        provider_factory=provider_factory,
        circuit_breaker_registry=Mock(),
        cost_calculator=Mock(spec=CostCalculator),
    )

    assert service.fallback_executor.enabled is False


def test_get_chat_service_creates_new_prompt_builder() -> None:
    provider_factory = Mock(spec=ProviderFactory)
    provider_factory.settings = SimpleNamespace(
        provider_fallback_enabled=True,
    )

    dependencies = {
        "container": create_test_container(),
        "provider_factory": provider_factory,
        "circuit_breaker_registry": Mock(),
        "cost_calculator": Mock(spec=CostCalculator),
    }

    first_service = get_chat_service(**dependencies)
    second_service = get_chat_service(**dependencies)

    assert first_service.prompt_builder is not second_service.prompt_builder
