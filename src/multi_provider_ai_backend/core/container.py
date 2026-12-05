from dataclasses import dataclass

from multi_provider_ai_backend.core.config import Settings
from multi_provider_ai_backend.providers.factory import ProviderFactory
from multi_provider_ai_backend.resilience.circuit_breaker_registry import (
    CircuitBreakerRegistry,
)


@dataclass(slots=True)
class ApplicationContainer:
    settings: Settings
    provider_factory: ProviderFactory
    circuit_breaker_registry: CircuitBreakerRegistry | None = None
