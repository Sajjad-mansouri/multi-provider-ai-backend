from collections.abc import AsyncIterator
from decimal import Decimal

from fastapi.testclient import TestClient

from multi_provider_ai_backend.core.config import Settings
from multi_provider_ai_backend.dependencies.streaming import (
    get_streaming_service,
)
from multi_provider_ai_backend.dependencies.usage import get_usage_service
from multi_provider_ai_backend.main import create_app
from multi_provider_ai_backend.providers.models import (
    ChatCompletionStreamChunk,
    TokenUsage,
)
from multi_provider_ai_backend.schemas.chat import (
    ChatCompletionInput,
    ChatCompletionStreamUsageOutput,
)


class FakeStreamingService:
    def __init__(self, *, include_usage: bool = True) -> None:
        self.include_usage = include_usage
        self.closed = False

    async def stream(
        self,
        request: ChatCompletionInput,
    ) -> AsyncIterator[ChatCompletionStreamChunk | ChatCompletionStreamUsageOutput]:
        try:
            yield ChatCompletionStreamChunk(
                content="Hello",
                provider="coarena",
                model="gpt-6-luna",
            )

            yield ChatCompletionStreamChunk(
                content=" world",
                provider="coarena",
                model="gpt-6-luna",
            )

            if self.include_usage:
                yield ChatCompletionStreamUsageOutput(
                    provider="coarena",
                    model="gpt-6-luna",
                    usage=TokenUsage(
                        input_tokens=100,
                        output_tokens=50,
                        total_tokens=150,
                    ),
                    estimated_cost=Decimal("0.0003"),
                )

        finally:
            self.closed = True


class FakeUsageService:
    def __init__(self, *, result: bool = True) -> None:
        self.result = result
        self.calls: list[dict] = []

    async def record_usage_best_effort(
        self,
        **kwargs,
    ) -> bool:
        self.calls.append(kwargs)
        return self.result


def create_streaming_test_client(
    streaming_service: FakeStreamingService,
    usage_service: FakeUsageService,
) -> TestClient:
    app = create_app(Settings(_env_file=None))

    app.dependency_overrides[get_streaming_service] = lambda: streaming_service
    app.dependency_overrides[get_usage_service] = lambda: usage_service

    return TestClient(app)


def test_streaming_endpoint_returns_chunks_usage_and_done() -> None:
    streaming_service = FakeStreamingService()
    usage_service = FakeUsageService()

    with create_streaming_test_client(
        streaming_service,
        usage_service,
    ) as client:
        response = client.post(
            "/chat/completions/stream",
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
    assert response.headers["content-type"].startswith("text/event-stream")

    assert 'event: chunk\ndata: {"content":"Hello"' in response.text
    assert 'event: chunk\ndata: {"content":" world"' in response.text
    assert "event: usage" in response.text
    assert "event: done" in response.text

    assert response.text.index("event: chunk") < response.text.index("event: usage")
    assert response.text.index("event: usage") < response.text.index("event: done")

    assert streaming_service.closed is True


def test_streaming_endpoint_records_usage_with_request_id() -> None:
    streaming_service = FakeStreamingService()
    usage_service = FakeUsageService()

    with create_streaming_test_client(
        streaming_service,
        usage_service,
    ) as client:
        response = client.post(
            "/chat/completions/stream",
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
    assert len(usage_service.calls) == 1

    recorded_usage = usage_service.calls[0]

    assert recorded_usage["request_id"] == response.headers["x-request-id"]
    assert recorded_usage["provider"] == "coarena"
    assert recorded_usage["model"] == "gpt-6-luna"
    assert recorded_usage["input_tokens"] == 100
    assert recorded_usage["output_tokens"] == 50
    assert recorded_usage["total_tokens"] == 150
    assert recorded_usage["cached_input_tokens"] is None
    assert recorded_usage["estimated_cost"] == Decimal("0.0003")


def test_streaming_continues_when_usage_persistence_fails() -> None:
    streaming_service = FakeStreamingService()
    usage_service = FakeUsageService(result=False)

    with create_streaming_test_client(
        streaming_service,
        usage_service,
    ) as client:
        response = client.post(
            "/chat/completions/stream",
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
    assert "event: chunk" in response.text
    assert "event: usage" in response.text
    assert "event: done" in response.text
    assert len(usage_service.calls) == 1
    assert streaming_service.closed is True


def test_streaming_without_usage_event_does_not_record_usage() -> None:
    streaming_service = FakeStreamingService(include_usage=False)
    usage_service = FakeUsageService()

    with create_streaming_test_client(
        streaming_service,
        usage_service,
    ) as client:
        response = client.post(
            "/chat/completions/stream",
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
    assert "event: chunk" in response.text
    assert "event: usage" not in response.text
    assert "event: done" in response.text
    assert usage_service.calls == []
    assert streaming_service.closed is True
