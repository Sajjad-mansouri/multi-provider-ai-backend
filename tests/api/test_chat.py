from fastapi.testclient import TestClient

from multi_provider_ai_backend.core.config import Settings
from multi_provider_ai_backend.dependencies.chat import get_chat_service
from multi_provider_ai_backend.main import create_app
from multi_provider_ai_backend.providers.models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
)


class FakeChatService:
    async def complete(
        self,
        request: ChatCompletionRequest,
    ) -> ChatCompletionResponse:
        return ChatCompletionResponse(
            content="Hello from the fake chat service",
            provider="coarena",
            model="gpt-6-luna",
        )


def test_chat_completion_endpoint_returns_response() -> None:
    app = create_app(Settings(_env_file=None))

    app.dependency_overrides[get_chat_service] = FakeChatService

    with TestClient(app) as client:
        response = client.post(
            "/chat/completions",
            json={
                "messages": [
                    {
                        "role": "user",
                        "content": "Hello",
                    }
                ],
                "provider": "coarena",
            },
        )

    assert response.status_code == 200
    assert response.json() == {
        "content": "Hello from the fake chat service",
        "provider": "coarena",
        "model": "gpt-6-luna",
    }


def test_chat_completion_endpoint_rejects_empty_messages() -> None:
    app = create_app(Settings(_env_file=None))

    app.dependency_overrides[get_chat_service] = FakeChatService

    with TestClient(app) as client:
        response = client.post(
            "/chat/completions",
            json={
                "messages": [],
            },
        )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


def test_chat_completion_endpoint_rejects_invalid_role() -> None:
    app = create_app(Settings(_env_file=None))

    app.dependency_overrides[get_chat_service] = FakeChatService

    with TestClient(app) as client:
        response = client.post(
            "/chat/completions",
            json={
                "messages": [
                    {
                        "role": "invalid-role",
                        "content": "Hello",
                    }
                ],
            },
        )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


def test_chat_completion_endpoint_rejects_unknown_fields() -> None:
    app = create_app(Settings(_env_file=None))

    app.dependency_overrides[get_chat_service] = FakeChatService

    with TestClient(app) as client:
        response = client.post(
            "/chat/completions",
            json={
                "messages": [
                    {
                        "role": "user",
                        "content": "Hello",
                    }
                ],
                "unknown_field": "not allowed",
            },
        )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"
