from fastapi.testclient import TestClient

from multi_provider_ai_backend.core.config import Settings
from multi_provider_ai_backend.main import create_app


def test_health_endpoints_with_real_postgresql(
    test_database_url: str,
) -> None:
    settings = Settings(
        environment="testing",
        database_url=test_database_url,
        database_health_check_timeout=3.0,
        _env_file=None,
    )

    app = create_app(settings=settings)

    with TestClient(app) as client:
        live_response = client.get("/health/live")

        assert live_response.status_code == 200
        assert live_response.json() == {"status": "ok"}

        ready_response = client.get("/health/ready")

        assert ready_response.status_code == 200
        assert ready_response.json() == {"status": "ok"}
