from fastapi.testclient import TestClient

from multi_provider_ai_backend.core.config import Settings
from multi_provider_ai_backend.main import create_app
from multi_provider_ai_backend.observability.tracing import TracingManager


def test_application_creates_independent_tracing_manager() -> None:
    settings = Settings(
        environment="testing",
        tracing_service_name="test-ai-backend",
        _env_file=None,
    )

    app = create_app(settings=settings)

    tracing = app.state.tracing

    assert isinstance(tracing, TracingManager)
    assert tracing.provider.resource.attributes["service.name"] == "test-ai-backend"

    tracing.shutdown()


def test_each_application_has_an_independent_tracer_provider() -> None:
    settings = Settings(
        environment="testing",
        _env_file=None,
    )

    first_app = create_app(settings=settings)
    second_app = create_app(settings=settings)

    first_tracing = first_app.state.tracing
    second_tracing = second_app.state.tracing

    assert first_tracing is not second_tracing
    assert first_tracing.provider is not second_tracing.provider

    first_tracing.shutdown()
    second_tracing.shutdown()


def test_tracing_manager_is_shutdown_during_application_shutdown() -> None:
    settings = Settings(
        environment="testing",
        _env_file=None,
    )

    app = create_app(settings=settings)
    tracing = app.state.tracing

    flush_calls = 0
    shutdown_calls = 0

    original_force_flush = tracing.force_flush
    original_shutdown = tracing.shutdown

    def track_force_flush(timeout_millis: int = 30000) -> bool:
        nonlocal flush_calls
        flush_calls += 1
        return original_force_flush(timeout_millis)

    def track_shutdown() -> None:
        nonlocal shutdown_calls
        shutdown_calls += 1
        original_shutdown()

    tracing.force_flush = track_force_flush
    tracing.shutdown = track_shutdown

    with TestClient(app):
        assert flush_calls == 0
        assert shutdown_calls == 0

    assert flush_calls == 1
    assert shutdown_calls == 1
