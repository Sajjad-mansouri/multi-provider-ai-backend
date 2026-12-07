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


@pytest.mark.asyncio
async def test_lifespan_releases_resources_when_trace_flush_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(_env_file=None)

    tracing = Mock()
    tracing.get_tracer.return_value = Mock()
    tracing.force_flush.side_effect = RuntimeError("Sensitive trace error")

    http_client = Mock()
    http_client.aclose = AsyncMock()

    database_engine = Mock()
    database_engine.dispose = AsyncMock()

    monkeypatch.setattr(
        "multi_provider_ai_backend.lifespan.configure_logging",
        Mock(),
    )
    monkeypatch.setattr(
        "multi_provider_ai_backend.lifespan.httpx.AsyncClient",
        Mock(return_value=http_client),
    )
    monkeypatch.setattr(
        "multi_provider_ai_backend.lifespan.create_database_engine",
        Mock(return_value=database_engine),
    )
    monkeypatch.setattr(
        "multi_provider_ai_backend.lifespan.create_session_factory",
        Mock(),
    )

    app = SimpleNamespace(
        state=SimpleNamespace(
            settings=settings,
            metrics=MetricsCollector(),
            tracing=tracing,
        ),
    )

    async with lifespan(app):
        assert hasattr(app.state, "container")

    assert not hasattr(app.state, "container")

    tracing.force_flush.assert_called_once()
    tracing.shutdown.assert_called_once()

    database_engine.dispose.assert_awaited_once()
    http_client.aclose.assert_awaited_once()


@pytest.mark.asyncio
async def test_lifespan_closes_http_client_when_database_disposal_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(_env_file=None)

    tracing = Mock()
    tracing.get_tracer.return_value = Mock()

    http_client = Mock()
    http_client.aclose = AsyncMock()

    database_engine = Mock()
    database_engine.dispose = AsyncMock(
        side_effect=RuntimeError("Database disposal failed"),
    )

    monkeypatch.setattr(
        "multi_provider_ai_backend.lifespan.configure_logging",
        Mock(),
    )
    monkeypatch.setattr(
        "multi_provider_ai_backend.lifespan.httpx.AsyncClient",
        Mock(return_value=http_client),
    )
    monkeypatch.setattr(
        "multi_provider_ai_backend.lifespan.create_database_engine",
        Mock(return_value=database_engine),
    )
    monkeypatch.setattr(
        "multi_provider_ai_backend.lifespan.create_session_factory",
        Mock(),
    )

    app = SimpleNamespace(
        state=SimpleNamespace(
            settings=settings,
            metrics=MetricsCollector(),
            tracing=tracing,
        ),
    )

    async with lifespan(app):
        pass

    tracing.shutdown.assert_called_once()
    database_engine.dispose.assert_awaited_once()
    http_client.aclose.assert_awaited_once()


@pytest.mark.asyncio
async def test_lifespan_releases_database_when_tracing_shutdown_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(_env_file=None)

    tracing = Mock()
    tracing.get_tracer.return_value = Mock()
    tracing.shutdown.side_effect = RuntimeError("Tracing shutdown failed")

    http_client = Mock()
    http_client.aclose = AsyncMock()

    database_engine = Mock()
    database_engine.dispose = AsyncMock()

    monkeypatch.setattr(
        "multi_provider_ai_backend.lifespan.configure_logging",
        Mock(),
    )
    monkeypatch.setattr(
        "multi_provider_ai_backend.lifespan.httpx.AsyncClient",
        Mock(return_value=http_client),
    )
    monkeypatch.setattr(
        "multi_provider_ai_backend.lifespan.create_database_engine",
        Mock(return_value=database_engine),
    )
    monkeypatch.setattr(
        "multi_provider_ai_backend.lifespan.create_session_factory",
        Mock(),
    )

    app = SimpleNamespace(
        state=SimpleNamespace(
            settings=settings,
            metrics=MetricsCollector(),
            tracing=tracing,
        ),
    )

    async with lifespan(app):
        pass

    tracing.force_flush.assert_called_once()
    tracing.shutdown.assert_called_once()
    database_engine.dispose.assert_awaited_once()
    http_client.aclose.assert_awaited_once()


@pytest.mark.asyncio
async def test_lifespan_continues_when_http_client_shutdown_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(_env_file=None)

    tracing = Mock()
    tracing.get_tracer.return_value = Mock()

    http_client = Mock()
    http_client.aclose = AsyncMock(
        side_effect=RuntimeError("HTTP client shutdown failed"),
    )

    database_engine = Mock()
    database_engine.dispose = AsyncMock()

    monkeypatch.setattr(
        "multi_provider_ai_backend.lifespan.configure_logging",
        Mock(),
    )
    monkeypatch.setattr(
        "multi_provider_ai_backend.lifespan.httpx.AsyncClient",
        Mock(return_value=http_client),
    )
    monkeypatch.setattr(
        "multi_provider_ai_backend.lifespan.create_database_engine",
        Mock(return_value=database_engine),
    )
    monkeypatch.setattr(
        "multi_provider_ai_backend.lifespan.create_session_factory",
        Mock(),
    )

    app = SimpleNamespace(
        state=SimpleNamespace(
            settings=settings,
            metrics=MetricsCollector(),
            tracing=tracing,
        ),
    )

    async with lifespan(app):
        pass

    tracing.shutdown.assert_called_once()
    database_engine.dispose.assert_awaited_once()
    http_client.aclose.assert_awaited_once()


@pytest.mark.asyncio
async def test_lifespan_releases_resources_in_correct_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(_env_file=None)
    shutdown_events: list[str] = []

    tracing = Mock()
    tracing.get_tracer.return_value = Mock()

    def force_flush() -> bool:
        shutdown_events.append("tracing.force_flush")
        return True

    def tracing_shutdown() -> None:
        shutdown_events.append("tracing.shutdown")

    tracing.force_flush.side_effect = force_flush
    tracing.shutdown.side_effect = tracing_shutdown

    http_client = Mock()

    async def close_http_client() -> None:
        shutdown_events.append("http_client.aclose")

    http_client.aclose = AsyncMock(side_effect=close_http_client)

    database_engine = Mock()

    async def dispose_database_engine() -> None:
        shutdown_events.append("database_engine.dispose")

    database_engine.dispose = AsyncMock(
        side_effect=dispose_database_engine,
    )

    monkeypatch.setattr(
        "multi_provider_ai_backend.lifespan.configure_logging",
        Mock(),
    )
    monkeypatch.setattr(
        "multi_provider_ai_backend.lifespan.httpx.AsyncClient",
        Mock(return_value=http_client),
    )
    monkeypatch.setattr(
        "multi_provider_ai_backend.lifespan.create_database_engine",
        Mock(return_value=database_engine),
    )
    monkeypatch.setattr(
        "multi_provider_ai_backend.lifespan.create_session_factory",
        Mock(),
    )

    app = SimpleNamespace(
        state=SimpleNamespace(
            settings=settings,
            metrics=MetricsCollector(),
            tracing=tracing,
        ),
    )

    async with lifespan(app):
        assert hasattr(app.state, "container")

    assert not hasattr(app.state, "container")

    assert shutdown_events == [
        "tracing.force_flush",
        "tracing.shutdown",
        "database_engine.dispose",
        "http_client.aclose",
    ]


@pytest.mark.asyncio
async def test_lifespan_disposes_database_when_http_client_creation_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(_env_file=None)

    tracing = Mock()

    database_engine = Mock()
    database_engine.dispose = AsyncMock()

    create_database_engine = Mock(return_value=database_engine)

    monkeypatch.setattr(
        "multi_provider_ai_backend.lifespan.configure_logging",
        Mock(),
    )
    monkeypatch.setattr(
        "multi_provider_ai_backend.lifespan.create_database_engine",
        create_database_engine,
    )
    monkeypatch.setattr(
        "multi_provider_ai_backend.lifespan.create_session_factory",
        Mock(),
    )
    monkeypatch.setattr(
        "multi_provider_ai_backend.lifespan.httpx.AsyncClient",
        Mock(side_effect=RuntimeError("HTTP client creation failed")),
    )

    app = SimpleNamespace(
        state=SimpleNamespace(
            settings=settings,
            metrics=MetricsCollector(),
            tracing=tracing,
        ),
    )

    with pytest.raises(
        RuntimeError,
        match="HTTP client creation failed",
    ):
        async with lifespan(app):
            pass

    create_database_engine.assert_called_once()
    database_engine.dispose.assert_awaited_once()

    tracing.force_flush.assert_called_once()
    tracing.shutdown.assert_called_once()

    assert not hasattr(app.state, "container")


@pytest.mark.asyncio
async def test_lifespan_disposes_database_when_session_factory_creation_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(_env_file=None)

    tracing = Mock()

    database_engine = Mock()
    database_engine.dispose = AsyncMock()

    create_database_engine = Mock(return_value=database_engine)
    create_session_factory = Mock(
        side_effect=RuntimeError("Session factory creation failed"),
    )
    create_http_client = Mock()

    monkeypatch.setattr(
        "multi_provider_ai_backend.lifespan.configure_logging",
        Mock(),
    )
    monkeypatch.setattr(
        "multi_provider_ai_backend.lifespan.create_database_engine",
        create_database_engine,
    )
    monkeypatch.setattr(
        "multi_provider_ai_backend.lifespan.create_session_factory",
        create_session_factory,
    )
    monkeypatch.setattr(
        "multi_provider_ai_backend.lifespan.httpx.AsyncClient",
        create_http_client,
    )

    app = SimpleNamespace(
        state=SimpleNamespace(
            settings=settings,
            metrics=MetricsCollector(),
            tracing=tracing,
        ),
    )

    with pytest.raises(
        RuntimeError,
        match="Session factory creation failed",
    ):
        async with lifespan(app):
            pass

    create_database_engine.assert_called_once()
    create_session_factory.assert_called_once_with(database_engine)

    database_engine.dispose.assert_awaited_once()
    create_http_client.assert_not_called()

    tracing.force_flush.assert_called_once()
    tracing.shutdown.assert_called_once()

    assert not hasattr(app.state, "container")
