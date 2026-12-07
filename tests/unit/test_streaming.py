from collections.abc import AsyncIterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from multi_provider_ai_backend.api.routes.chat import router
from multi_provider_ai_backend.core.exceptions import (
    ProviderAPIException,
)
from multi_provider_ai_backend.dependencies.streaming import (
    get_streaming_service,
)
from multi_provider_ai_backend.dependencies.usage import get_usage_service
from multi_provider_ai_backend.providers.models import (
    ChatCompletionStreamChunk,
)
from multi_provider_ai_backend.schemas.chat import ChatCompletionInput


class FakeStreamingService:
    async def stream(
        self,
        request: ChatCompletionInput,
    ) -> AsyncIterator[ChatCompletionStreamChunk]:
        yield ChatCompletionStreamChunk(
            content="Hello",
            provider="gemini",
            model="gemini-test",
        )

        yield ChatCompletionStreamChunk(
            content=" world!",
            provider="gemini",
            model="gemini-test",
        )


class FailingStreamingService:
    async def stream(
        self,
        request: ChatCompletionInput,
    ) -> AsyncIterator[ChatCompletionStreamChunk]:
        yield ChatCompletionStreamChunk(
            content="Partial response",
            provider="gemini",
            model="gemini-test",
        )

        raise ProviderAPIException(
            provider="gemini",
            message="Provider request failed.",
            provider_status_code=503,
        )


class UnexpectedFailingStreamingService:
    async def stream(
        self,
        request: ChatCompletionInput,
    ) -> AsyncIterator[ChatCompletionStreamChunk]:
        raise RuntimeError("Internal provider error.")

        yield


class FakeUsageService:
    async def record_usage_best_effort(
        self,
        **kwargs,
    ) -> bool:
        return True


@pytest.fixture
def app() -> FastAPI:
    application = FastAPI()
    application.include_router(router)

    application.dependency_overrides[get_streaming_service] = lambda: FakeStreamingService()
    application.dependency_overrides[get_usage_service] = lambda: FakeUsageService()

    return application


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    return TestClient(app)


def test_streaming_endpoint_returns_sse_response(
    client: TestClient,
) -> None:
    response = client.post(
        "/chat/completions/stream",
        json={
            "messages": [
                {
                    "role": "user",
                    "content": "Hello",
                },
            ],
        },
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith(
        "text/event-stream",
    )


def test_streaming_endpoint_returns_chunks_and_done_event(
    client: TestClient,
) -> None:
    response = client.post(
        "/chat/completions/stream",
        json={
            "messages": [
                {
                    "role": "user",
                    "content": "Hello",
                },
            ],
        },
    )

    assert "event: chunk" in response.text
    assert '"content":"Hello"' in response.text
    assert '"content":" world!"' in response.text
    assert "event: done" in response.text
    assert '"status":"completed"' in response.text


def test_streaming_endpoint_returns_error_event(
    app: FastAPI,
) -> None:
    app.dependency_overrides[get_streaming_service] = lambda: FailingStreamingService()

    with TestClient(app) as test_client:
        response = test_client.post(
            "/chat/completions/stream",
            json={
                "messages": [
                    {
                        "role": "user",
                        "content": "Hello",
                    },
                ],
            },
        )

    assert response.status_code == 200
    assert "event: chunk" in response.text
    assert "event: error" in response.text
    assert "PROVIDER_API_ERROR" in response.text
    assert "Provider request failed." in response.text
    assert "event: done" not in response.text


def test_streaming_endpoint_hides_unexpected_exception(
    app: FastAPI,
) -> None:
    app.dependency_overrides[get_streaming_service] = lambda: UnexpectedFailingStreamingService()

    with TestClient(app) as test_client:
        response = test_client.post(
            "/chat/completions/stream",
            json={
                "messages": [
                    {
                        "role": "user",
                        "content": "Hello",
                    },
                ],
            },
        )

    assert response.status_code == 200
    assert "event: error" in response.text
    assert "INTERNAL_STREAM_ERROR" in response.text
    assert "Internal provider error." not in response.text


def test_streaming_endpoint_rejects_invalid_request(
    client: TestClient,
) -> None:
    response = client.post(
        "/chat/completions/stream",
        json={
            "messages": [],
        },
    )

    assert response.status_code == 422
