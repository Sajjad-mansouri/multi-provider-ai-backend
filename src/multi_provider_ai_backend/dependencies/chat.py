from typing import Annotated

from fastapi import Depends, Request

from multi_provider_ai_backend.dependencies.container import (
    CircuitBreakerRegistryDep,
)
from multi_provider_ai_backend.dependencies.cost import CostCalculatorDep
from multi_provider_ai_backend.dependencies.providers import ProviderFactoryDep
from multi_provider_ai_backend.observability.metrics import MetricsCollector
from multi_provider_ai_backend.prompts.builder import PromptBuilder
from multi_provider_ai_backend.resilience.fallback import (
    ProviderFallbackExecutor,
)
from multi_provider_ai_backend.services.chat import ChatService


def get_chat_service(
    request: Request,
    provider_factory: ProviderFactoryDep,
    circuit_breaker_registry: CircuitBreakerRegistryDep,
    cost_calculator: CostCalculatorDep,
) -> ChatService:
    tracing_manager = request.app.state.tracing

    tracer = tracing_manager.get_tracer(
        "multi_provider_ai_backend.services.chat",
    )

    metrics: MetricsCollector | None = getattr(
        request.app.state,
        "metrics",
        None,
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
        metrics=metrics,
    )


ChatServiceDep = Annotated[ChatService, Depends(get_chat_service)]
