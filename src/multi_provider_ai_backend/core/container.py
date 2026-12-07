from dataclasses import dataclass

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
)

from multi_provider_ai_backend.core.config import Settings
from multi_provider_ai_backend.observability.metrics import MetricsCollector
from multi_provider_ai_backend.observability.tracing import TracingManager
from multi_provider_ai_backend.providers.factory import ProviderFactory
from multi_provider_ai_backend.resilience.circuit_breaker_registry import (
    CircuitBreakerRegistry,
)
from multi_provider_ai_backend.services.cost import CostCalculator


@dataclass(slots=True)
class ApplicationContainer:
    settings: Settings
    provider_factory: ProviderFactory
    metrics: MetricsCollector
    tracing: TracingManager
    cost_calculator: CostCalculator
    database_engine: AsyncEngine
    session_factory: async_sessionmaker[AsyncSession]
    circuit_breaker_registry: CircuitBreakerRegistry | None = None
