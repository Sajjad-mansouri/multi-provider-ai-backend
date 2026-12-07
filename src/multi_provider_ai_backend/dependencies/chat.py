from typing import Annotated

from fastapi import Depends

from multi_provider_ai_backend.dependencies.container import (
    CircuitBreakerRegistryDep,
    ContainerDep,
)
from multi_provider_ai_backend.dependencies.cost import CostCalculatorDep
from multi_provider_ai_backend.dependencies.providers import ProviderFactoryDep
from multi_provider_ai_backend.prompts.builder import PromptBuilder
from multi_provider_ai_backend.resilience.fallback import (
    ProviderFallbackExecutor,
)
from multi_provider_ai_backend.services.chat import ChatService


def get_chat_service(
    container: ContainerDep,
    provider_factory: ProviderFactoryDep,
    circuit_breaker_registry: CircuitBreakerRegistryDep,
    cost_calculator: CostCalculatorDep,
) -> ChatService:
    tracer = container.tracing.get_tracer(
        "multi_provider_ai_backend.services.chat",
    )

    return ChatService(
        provider_factory=provider_factory,
        prompt_builder=PromptBuilder(),
        circuit_breaker_registry=circuit_breaker_registry,
        fallback_executor=ProviderFallbackExecutor(
            enabled=provider_factory.settings.provider_fallback_enabled,
        ),
        cost_calculator=cost_calculator,
        tracer=tracer,
        metrics=container.metrics,
    )


ChatServiceDep = Annotated[ChatService, Depends(get_chat_service)]
