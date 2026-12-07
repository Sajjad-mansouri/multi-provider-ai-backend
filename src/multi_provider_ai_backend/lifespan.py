import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI

from multi_provider_ai_backend.core.container import ApplicationContainer
from multi_provider_ai_backend.core.logging import configure_logging
from multi_provider_ai_backend.db.engine import (
    create_database_engine,
    create_session_factory,
)
from multi_provider_ai_backend.providers.coarena.adapter import CoarenaProvider
from multi_provider_ai_backend.providers.factory import ProviderFactory
from multi_provider_ai_backend.providers.gemini.adapter import GeminiProvider
from multi_provider_ai_backend.providers.registry import ProviderRegistry
from multi_provider_ai_backend.resilience.circuit_breaker import (
    CircuitBreakerPolicy,
)
from multi_provider_ai_backend.resilience.circuit_breaker_registry import (
    CircuitBreakerRegistry,
)
from multi_provider_ai_backend.resilience.timeout import TimeoutPolicy
from multi_provider_ai_backend.services.cost import CostCalculator
from multi_provider_ai_backend.services.pricing import PricingRegistry

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = app.state.settings

    configure_logging(settings.log_level)

    database_engine = None
    http_client = None
    tracing = getattr(app.state, "tracing", None)

    try:
        database_engine = create_database_engine(
            database_url=settings.database_url.get_secret_value(),
            echo=settings.database_echo,
        )

        session_factory = create_session_factory(database_engine)

        timeout_policy = TimeoutPolicy(
            connect=settings.provider_connect_timeout,
            read=settings.provider_read_timeout,
            write=settings.provider_write_timeout,
            pool=settings.provider_pool_timeout,
        )

        http_client = httpx.AsyncClient(
            timeout=timeout_policy.to_httpx_timeout(),
        )

        provider_registry = ProviderRegistry()

        provider_registry.register(
            "gemini",
            lambda: GeminiProvider(
                api_key=(
                    settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else None
                ),
                model=settings.gemini_model,
                http_client=http_client,
            ),
        )

        provider_registry.register(
            "coarena",
            lambda: CoarenaProvider(
                api_key=(
                    settings.coarena_api_key.get_secret_value()
                    if settings.coarena_api_key
                    else None
                ),
                model=settings.coarena_model,
                http_client=http_client,
            ),
        )

        metrics = app.state.metrics

        tracer = tracing.get_tracer(
            "multi_provider_ai_backend.providers",
        )

        provider_factory = ProviderFactory(
            settings=settings,
            registry=provider_registry,
            metrics=metrics,
            tracer=tracer,
        )

        pricing_registry = PricingRegistry.from_settings(settings)

        cost_calculator = CostCalculator(
            pricing_registry=pricing_registry,
        )

        circuit_breaker_policy = CircuitBreakerPolicy(
            failure_threshold=settings.circuit_breaker_failure_threshold,
            recovery_timeout=settings.circuit_breaker_recovery_timeout,
        )

        circuit_breaker_registry = CircuitBreakerRegistry(
            providers=("gemini", "coarena"),
            policy=circuit_breaker_policy,
        )

        container = ApplicationContainer(
            settings=settings,
            provider_factory=provider_factory,
            metrics=metrics,
            tracing=tracing,
            cost_calculator=cost_calculator,
            circuit_breaker_registry=circuit_breaker_registry,
            database_engine=database_engine,
            session_factory=session_factory,
        )

        app.state.container = container

        logger.info(
            "Application startup completed",
            extra={"app_name": settings.app_name},
        )

        yield

    finally:
        if hasattr(app.state, "container"):
            del app.state.container

        if tracing is not None:
            try:
                flush_succeeded = tracing.force_flush()

                if not flush_succeeded:
                    logger.warning("OpenTelemetry force flush did not complete successfully")

            except Exception as exc:
                logger.error(
                    "OpenTelemetry force flush failed",
                    extra={"error_type": type(exc).__name__},
                )

            try:
                tracing.shutdown()

            except Exception as exc:
                logger.error(
                    "OpenTelemetry shutdown failed",
                    extra={"error_type": type(exc).__name__},
                )

        if database_engine is not None:
            try:
                await database_engine.dispose()

            except Exception as exc:
                logger.error(
                    "Database engine disposal failed",
                    extra={"error_type": type(exc).__name__},
                )

        if http_client is not None:
            try:
                await http_client.aclose()

            except Exception as exc:
                logger.error(
                    "HTTP client shutdown failed",
                    extra={"error_type": type(exc).__name__},
                )

        logger.info("Application shutdown completed")
