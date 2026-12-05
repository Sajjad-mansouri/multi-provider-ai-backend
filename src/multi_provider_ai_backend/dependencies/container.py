from typing import Annotated

from fastapi import Depends, Request

from multi_provider_ai_backend.core.container import ApplicationContainer
from multi_provider_ai_backend.resilience.circuit_breaker_registry import (
    CircuitBreakerRegistry,
)


def get_container(request: Request) -> ApplicationContainer:
    return request.app.state.container


def get_circuit_breaker_registry(
    container: Annotated[
        ApplicationContainer,
        Depends(get_container),
    ],
) -> CircuitBreakerRegistry:
    if container.circuit_breaker_registry is None:
        raise RuntimeError("Circuit breaker registry is not initialized.")

    return container.circuit_breaker_registry


ContainerDep = Annotated[ApplicationContainer, Depends(get_container)]

CircuitBreakerRegistryDep = Annotated[
    CircuitBreakerRegistry,
    Depends(get_circuit_breaker_registry),
]
