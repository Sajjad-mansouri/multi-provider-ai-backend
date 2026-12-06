from decimal import Decimal

from fastapi.testclient import TestClient

from multi_provider_ai_backend.core.config import Settings
from multi_provider_ai_backend.dependencies.chat import get_chat_service
from multi_provider_ai_backend.main import create_app
from multi_provider_ai_backend.providers.models import TokenUsage
from multi_provider_ai_backend.schemas.chat import ChatCompletionInput


class FakeChatServiceWithUsage:
    async def complete(self, request: ChatCompletionInput):
        return type(
            "FakeChatResponse",
            (),
            {
                "content": "Hello from the fake chat service",
                "provider": "coarena",
                "model": "gpt-6-luna",
                "usage": TokenUsage(
                    input_tokens=100,
                    output_tokens=50,
                    total_tokens=150,
                ),
                "estimated_cost": Decimal("0.0003"),
            },
        )()


class FakeStructuredChatServiceWithUsage:
    async def complete(self, request: ChatCompletionInput):
        return type(
            "FakeStructuredChatResponse",
            (),
            {
                "content": {
                    "name": "John",
                    "age": 28,
                },
                "provider": "coarena",
                "model": "gpt-6-luna",
                "usage": TokenUsage(
                    input_tokens=100,
                    output_tokens=50,
                    total_tokens=150,
                ),
                "estimated_cost": Decimal("0.0003"),
            },
        )()


class FakeChatService:
    async def complete(self, request: ChatCompletionInput):
        return type(
            "FakeChatResponse",
            (),
            {
                "content": "Hello from the fake chat service",
                "provider": "coarena",
                "model": "gpt-6-luna",
                "usage": None,
                "estimated_cost": None,
            },
        )()


class FakeStructuredChatService:
    async def complete(self, request: ChatCompletionInput):
        return type(
            "FakeStructuredChatResponse",
            (),
            {
                "content": {
                    "name": "John",
                    "age": 28,
                },
                "provider": "coarena",
                "model": "gpt-6-luna",
                "usage": None,
                "estimated_cost": None,
            },
        )()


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


def test_chat_completion_endpoint_returns_structured_json() -> None:
    app = create_app(Settings(_env_file=None))

    app.dependency_overrides[get_chat_service] = FakeStructuredChatService

    with TestClient(app) as client:
        response = client.post(
            "/chat/completions",
            json={
                "messages": [
                    {
                        "role": "user",
                        "content": "Extract the name and age.",
                    }
                ],
                "provider": "coarena",
                "response_format": {
                    "type": "json",
                },
            },
        )

    assert response.status_code == 200
    assert response.json() == {
        "content": {
            "name": "John",
            "age": 28,
        },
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


def test_chat_completion_endpoint_rejects_invalid_response_format() -> None:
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
                "response_format": {
                    "type": "xml",
                },
            },
        )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


def test_chat_completion_endpoint_rejects_unknown_response_format_fields() -> None:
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
                "response_format": {
                    "type": "json",
                    "unknown_field": True,
                },
            },
        )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


def test_chat_completion_endpoint_returns_usage_and_cost() -> None:
    app = create_app(Settings(_env_file=None))

    app.dependency_overrides[get_chat_service] = FakeChatServiceWithUsage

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
        "usage": {
            "input_tokens": 100,
            "output_tokens": 50,
            "total_tokens": 150,
            "cached_input_tokens": None,
        },
        "estimated_cost": "0.0003",
    }


def test_structured_chat_endpoint_returns_usage_and_cost() -> None:
    app = create_app(Settings(_env_file=None))

    app.dependency_overrides[get_chat_service] = FakeStructuredChatServiceWithUsage

    with TestClient(app) as client:
        response = client.post(
            "/chat/completions",
            json={
                "messages": [
                    {
                        "role": "user",
                        "content": "Extract the name and age.",
                    }
                ],
                "provider": "coarena",
                "response_format": {
                    "type": "json",
                },
            },
        )

    assert response.status_code == 200
    assert response.json() == {
        "content": {
            "name": "John",
            "age": 28,
        },
        "provider": "coarena",
        "model": "gpt-6-luna",
        "usage": {
            "input_tokens": 100,
            "output_tokens": 50,
            "total_tokens": 150,
            "cached_input_tokens": None,
        },
        "estimated_cost": "0.0003",
    }
