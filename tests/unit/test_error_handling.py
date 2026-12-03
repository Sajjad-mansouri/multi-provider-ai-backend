from uuid import UUID

from fastapi.testclient import TestClient

from multi_provider_ai_backend.core.config import Settings
from multi_provider_ai_backend.core.exceptions import ResourceNotFoundException
from multi_provider_ai_backend.main import create_app


def test_application_exception_returns_standard_response() -> None:
    app = create_app(Settings())

    @app.get("/test/not-found")
    async def not_found_endpoint() -> None:
        raise ResourceNotFoundException()

    with TestClient(app) as client:
        response = client.get("/test/not-found")

    assert response.status_code == 404

    data = response.json()

    assert data["error"]["code"] == "RESOURCE_NOT_FOUND"
    assert data["error"]["message"] == "The requested resource was not found."
    assert data["error"]["request_id"] == response.headers["x-request-id"]


def test_http_exception_returns_standard_response() -> None:
    app = create_app(Settings())

    with TestClient(app) as client:
        response = client.get("/this-route-does-not-exist")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "HTTP_ERROR"
    assert response.json()["error"]["request_id"] == response.headers["x-request-id"]


def test_validation_exception_returns_standard_response() -> None:
    app = create_app(Settings())

    @app.get("/test/validation")
    async def validation_endpoint(limit: int) -> dict[str, int]:
        return {"limit": limit}

    with TestClient(app) as client:
        response = client.get("/test/validation?limit=invalid")

    assert response.status_code == 422

    data = response.json()

    assert data["error"]["code"] == "VALIDATION_ERROR"
    assert data["error"]["message"] == "Request Validation failed."
    assert data["error"]["details"][0]["type"] == "int_parsing"


def test_unexpected_exception_returns_safe_response() -> None:
    app = create_app(Settings())

    @app.get("/test/internal-error")
    async def internal_error_endpoint() -> None:
        raise RuntimeError("Sensitive internal information")

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/test/internal-error")

    print("STATUS:", response.status_code)
    print("HEADERS:", dict(response.headers))
    print("BODY:", repr(response.text))

    assert response.status_code == 500

    data = response.json()

    assert data["error"]["code"] == "INTERNAL_SERVER_ERROR"
    assert data["error"]["message"] == "An unexpected error occurred."
    assert "Sensitive internal information" not in response.text


def test_request_id_and_process_time_headers() -> None:
    app = create_app(Settings())

    with TestClient(app) as client:
        response = client.get("/health")

    request_id = response.headers["x-request-id"]
    process_time = response.headers["x-process-time"]

    UUID(request_id)

    assert float(process_time) >= 0
