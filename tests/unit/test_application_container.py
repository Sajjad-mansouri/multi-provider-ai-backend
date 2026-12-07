from unittest.mock import Mock

from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker

from multi_provider_ai_backend.core.config import Settings
from multi_provider_ai_backend.core.container import ApplicationContainer
from multi_provider_ai_backend.observability.metrics import MetricsCollector
from multi_provider_ai_backend.observability.tracing import TracingManager
from multi_provider_ai_backend.providers.factory import ProviderFactory
from multi_provider_ai_backend.resilience.circuit_breaker_registry import (
    CircuitBreakerRegistry,
)
from multi_provider_ai_backend.services.cost import CostCalculator


def test_application_container_stores_shared_dependencies() -> None:
    settings = Settings(_env_file=None)
    provider_factory = Mock(spec=ProviderFactory)
    metrics = Mock(spec=MetricsCollector)
    tracing = Mock(spec=TracingManager)
    cost_calculator = Mock(spec=CostCalculator)
    database_engine = Mock(spec=AsyncEngine)
    session_factory = Mock(spec=async_sessionmaker)
    circuit_breaker_registry = Mock(spec=CircuitBreakerRegistry)

    container = ApplicationContainer(
        settings=settings,
        provider_factory=provider_factory,
        metrics=metrics,
        tracing=tracing,
        cost_calculator=cost_calculator,
        database_engine=database_engine,
        session_factory=session_factory,
        circuit_breaker_registry=circuit_breaker_registry,
    )

    assert container.settings is settings
    assert container.provider_factory is provider_factory
    assert container.metrics is metrics
    assert container.tracing is tracing
    assert container.cost_calculator is cost_calculator
    assert container.database_engine is database_engine
    assert container.session_factory is session_factory
    assert container.circuit_breaker_registry is circuit_breaker_registry


def test_application_container_allows_missing_circuit_breaker_registry() -> None:
    container = ApplicationContainer(
        settings=Settings(_env_file=None),
        provider_factory=Mock(spec=ProviderFactory),
        metrics=Mock(spec=MetricsCollector),
        tracing=Mock(spec=TracingManager),
        cost_calculator=Mock(spec=CostCalculator),
        database_engine=Mock(spec=AsyncEngine),
        session_factory=Mock(spec=async_sessionmaker),
    )

    assert container.circuit_breaker_registry is None
