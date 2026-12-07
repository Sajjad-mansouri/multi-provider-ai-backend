from unittest.mock import Mock

from fastapi import FastAPI

from multi_provider_ai_backend.core.config import Settings
from multi_provider_ai_backend.main import create_app
from multi_provider_ai_backend.observability.metrics import MetricsCollector
from multi_provider_ai_backend.observability.tracing import TracingManager


def test_create_app_initializes_application_dependencies(
    monkeypatch,
) -> None:
    settings = Settings(_env_file=None)
    instrument_app = Mock()

    monkeypatch.setattr(
        "multi_provider_ai_backend.main.FastAPIInstrumentor.instrument_app",
        instrument_app,
    )

    app = create_app(settings=settings)

    assert isinstance(app, FastAPI)

    assert app.title == settings.app_name
    assert app.version == settings.app_version
    assert app.debug is settings.debug

    assert app.state.settings is settings
    assert isinstance(app.state.metrics, MetricsCollector)
    assert isinstance(app.state.tracing, TracingManager)

    instrument_app.assert_called_once_with(
        app,
        tracer_provider=app.state.tracing.provider,
    )
