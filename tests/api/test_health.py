import asyncio

from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError

from multi_provider_ai_backend.core.config import Settings
from multi_provider_ai_backend.core.container import ApplicationContainer
from multi_provider_ai_backend.main import create_app


class SlowFakeConnection:
    async def execute(self, statement: object) -> None:
        await asyncio.sleep(1)


class SlowFakeConnectionContext:
    async def __aenter__(self) -> SlowFakeConnection:
        return SlowFakeConnection()

    async def __aexit__(
        self,
        exc_type: object,
        exc_value: object,
        traceback: object,
    ) -> None:
        return None


class SlowFakeDatabaseEngine:
    def connect(self) -> SlowFakeConnectionContext:
        return SlowFakeConnectionContext()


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


def test_trusted_host_middleware_allows_configured_host() -> None:
    settings = Settings(
        environment="testing",
        trusted_hosts=["api.example.com"],
        _env_file=None,
    )

    app = create_app(settings=settings)

    with TestClient(app) as client:
        response = client.get(
            "/health",
            headers={"Host": "api.example.com"},
        )

    assert response.status_code == 200


def test_trusted_host_middleware_rejects_unconfigured_host() -> None:
    settings = Settings(
        environment="testing",
        trusted_hosts=["api.example.com"],
        _env_file=None,
    )

    app = create_app(settings=settings)

    with TestClient(app) as client:
        response = client.get(
            "/health",
            headers={"Host": "malicious.example.com"},
        )

    assert response.status_code == 400


def test_cors_middleware_allows_configured_origin() -> None:
    settings = Settings(
        environment="testing",
        cors_origins=["https://app.example.com"],
        _env_file=None,
    )

    app = create_app(settings=settings)

    with TestClient(app) as client:
        response = client.get(
            "/health",
            headers={
                "Origin": "https://app.example.com",
            },
        )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "https://app.example.com"
    assert response.headers["access-control-allow-credentials"] == "true"


def test_cors_middleware_rejects_unconfigured_origin() -> None:
    settings = Settings(
        environment="testing",
        cors_origins=["https://app.example.com"],
        _env_file=None,
    )

    app = create_app(settings=settings)

    with TestClient(app) as client:
        response = client.get(
            "/health",
            headers={
                "Origin": "https://malicious.example.com",
            },
        )

    assert response.status_code == 200
    assert "access-control-allow-origin" not in response.headers


def test_liveness_endpoint() -> None:
    settings = Settings(
        environment="testing",
        _env_file=None,
    )

    app = create_app(settings=settings)

    with TestClient(app) as client:
        response = client.get("/health/live")

        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


class FakeConnection:
    def __init__(self, should_fail: bool = False) -> None:
        self.should_fail = should_fail

    async def execute(self, statement: object) -> None:
        if self.should_fail:
            raise SQLAlchemyError("Sensitive database error")


class FakeConnectionContext:
    def __init__(self, connection: FakeConnection) -> None:
        self.connection = connection

    async def __aenter__(self) -> FakeConnection:
        return self.connection

    async def __aexit__(
        self,
        exc_type: object,
        exc_value: object,
        traceback: object,
    ) -> None:
        return None


class FakeDatabaseEngine:
    def __init__(self, should_fail: bool = False) -> None:
        self.should_fail = should_fail

    def connect(self) -> FakeConnectionContext:
        return FakeConnectionContext(FakeConnection(should_fail=self.should_fail))


def test_readiness_endpoint_returns_ok_when_database_is_available() -> None:
    settings = Settings(
        environment="testing",
        _env_file=None,
    )

    app = create_app(settings=settings)

    with TestClient(app) as client:
        app.state.container.database_engine = FakeDatabaseEngine()

        response = client.get("/health/ready")

        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


def test_readiness_endpoint_returns_503_when_database_is_unavailable() -> None:
    settings = Settings(
        environment="testing",
        _env_file=None,
    )

    app = create_app(settings=settings)

    with TestClient(app) as client:
        app.state.container.database_engine = FakeDatabaseEngine(
            should_fail=True,
        )

        response = client.get("/health/ready")

        assert response.status_code == 503
        assert response.json() == {"status": "unavailable"}
        assert "Sensitive database error" not in response.text


def test_liveness_remains_healthy_when_database_is_unavailable() -> None:
    settings = Settings(
        environment="testing",
        _env_file=None,
    )

    app = create_app(settings=settings)

    with TestClient(app) as client:
        app.state.container.database_engine = FakeDatabaseEngine(
            should_fail=True,
        )

        response = client.get("/health/live")

        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


def test_readiness_endpoint_returns_503_on_timeout() -> None:
    settings = Settings(
        environment="testing",
        database_health_check_timeout=0.01,
        _env_file=None,
    )

    app = create_app(settings=settings)

    with TestClient(app) as client:
        app.state.container.database_engine = SlowFakeDatabaseEngine()

        response = client.get("/health/ready")

        assert response.status_code == 503
        assert response.json() == {"status": "unavailable"}
