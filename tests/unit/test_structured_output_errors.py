from fastapi.testclient import TestClient

from multi_provider_ai_backend.core.config import Settings
from multi_provider_ai_backend.core.exceptions import (
    StructuredOutputParsingException,
)
from multi_provider_ai_backend.main import create_app


def test_structured_output_parsing_exception_returns_standard_response() -> None:
    app = create_app(Settings(_env_file=None))

    @app.get("/test/structured-output-error")
    async def structured_output_error() -> None:
        raise StructuredOutputParsingException()

    with TestClient(app) as client:
        response = client.get("/test/structured-output-error")

    assert response.status_code == 502

    data = response.json()

    assert data["error"]["code"] == "STRUCTURED_OUTPUT_INVALID_JSON"
    assert data["error"]["message"] == "The AI provider returned invalid JSON."
    assert data["error"]["request_id"] == response.headers["x-request-id"]
