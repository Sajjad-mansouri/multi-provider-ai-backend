from fastapi.testclient import TestClient

from multi_provider_ai_backend.core.config import Settings
from multi_provider_ai_backend.core.container import ApplicationContainer
from multi_provider_ai_backend.main import create_app


def test_health_endpoint() -> None:
    settings = Settings(
        app_name="Test Backend",
        app_version="1.0.0",
        environment="testing",
        _env_file=None,
    )

    app = create_app(settings=settings)

    with TestClient(app) as client:
        response = client.get("/health")

        assert response.status_code == 200
        assert response.json() == {
            "status": "ok",
            "app_name": "Test Backend",
            "version": "1.0.0",
        }


def test_application_container_is_created_during_startup() -> None:
    settings = Settings(
        environment="testing",
        _env_file=None,
    )

    app = create_app(settings=settings)

    with TestClient(app):
        assert hasattr(app.state, "container")

        container = app.state.container

        assert isinstance(container, ApplicationContainer)
        assert container.settings is settings


def test_application_container_is_removed_during_shutdown() -> None:
    settings = Settings(
        environment="testing",
        _env_file=None,
    )

    app = create_app(settings=settings)

    with TestClient(app):
        assert hasattr(app.state, "container")

    assert not hasattr(app.state, "container")
