from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from multi_provider_ai_backend.core.config import Settings
from multi_provider_ai_backend.lifespan import lifespan
from multi_provider_ai_backend.observability.metrics import MetricsCollector
from multi_provider_ai_backend.services.cost import CostCalculator


@pytest.mark.asyncio
async def test_lifespan_initializes_and_releases_application_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(_env_file=None)
    metrics = MetricsCollector()

    tracing = Mock()
    tracing.get_tracer.return_value = Mock()

    http_client = Mock()
    http_client.aclose = AsyncMock()

    database_engine = Mock()
    database_engine.dispose = AsyncMock()

    session_factory = Mock()

    create_database_engine = Mock(return_value=database_engine)
    create_session_factory = Mock(return_value=session_factory)

    configure_logging = Mock()

    monkeypatch.setattr(
        "multi_provider_ai_backend.lifespan.configure_logging",
        configure_logging,
    )
    monkeypatch.setattr(
        "multi_provider_ai_backend.lifespan.httpx.AsyncClient",
        Mock(return_value=http_client),
    )
    monkeypatch.setattr(
        "multi_provider_ai_backend.lifespan.create_database_engine",
        create_database_engine,
    )
    monkeypatch.setattr(
        "multi_provider_ai_backend.lifespan.create_session_factory",
        create_session_factory,
    )

    app = SimpleNamespace(
        state=SimpleNamespace(
            settings=settings,
            metrics=metrics,
            tracing=tracing,
        ),
    )

    async with lifespan(app):
        assert hasattr(app.state, "container")

        container = app.state.container

        assert container.settings is settings
        assert container.metrics is metrics
        assert container.tracing is tracing

        assert container.provider_factory.settings is settings
        assert container.provider_factory.metrics is metrics

        assert isinstance(container.cost_calculator, CostCalculator)
        assert container.circuit_breaker_registry is not None

        assert container.database_engine is database_engine
        assert container.session_factory is session_factory

        create_database_engine.assert_called_once_with(
            database_url=settings.database_url.get_secret_value(),
            echo=settings.database_echo,
        )
        create_session_factory.assert_called_once_with(database_engine)

        configure_logging.assert_called_once_with(settings.log_level)

        tracing.get_tracer.assert_called_once_with(
            "multi_provider_ai_backend.providers",
        )

    assert not hasattr(app.state, "container")

    tracing.force_flush.assert_called_once()
    tracing.shutdown.assert_called_once()

    database_engine.dispose.assert_awaited_once()
    http_client.aclose.assert_awaited_once()
