from fastapi.testclient import TestClient
from prometheus_client import CollectorRegistry, generate_latest

from multi_provider_ai_backend.main import create_app


def test_metrics_endpoint_returns_prometheus_metrics() -> None:
    app = create_app()

    with TestClient(app) as client:
        response = client.get("/metrics")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")


def test_metrics_endpoint_exposes_http_request_metrics() -> None:
    app = create_app()

    with TestClient(app) as client:
        client.get("/health")
        response = client.get("/metrics")

    assert response.status_code == 200
    assert "http_requests_total" in response.text
    assert 'method="GET"' in response.text
    assert 'route="/health"' in response.text


def test_metrics_endpoint_uses_application_registry() -> None:
    app = create_app()

    assert isinstance(
        app.state.metrics.registry,
        CollectorRegistry,
    )

    expected_output = generate_latest(app.state.metrics.registry)

    with TestClient(app) as client:
        response = client.get("/metrics")

    assert response.status_code == 200
    assert response.text == expected_output.decode()
