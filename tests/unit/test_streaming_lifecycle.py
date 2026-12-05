from collections.abc import AsyncIterator
from types import SimpleNamespace

import pytest

from multi_provider_ai_backend.api.routes.chat import _stream_chat_events
from multi_provider_ai_backend.providers.models import (
    ChatCompletionRequest,
    ChatCompletionStreamChunk,
)
from multi_provider_ai_backend.schemas.chat import ChatCompletionInput
from multi_provider_ai_backend.services.streaming import StreamingService


class LifecycleProvider:
    def __init__(self) -> None:
        self.stream_closed = False

    async def stream(
        self,
        request: ChatCompletionRequest,
    ) -> AsyncIterator[ChatCompletionStreamChunk]:
        try:
            yield ChatCompletionStreamChunk(
                content="First chunk",
                provider="gemini",
                model="gemini-test",
            )

            yield ChatCompletionStreamChunk(
                content="Second chunk",
                provider="gemini",
                model="gemini-test",
            )
        finally:
            self.stream_closed = True


class FakeProviderFactory:
    def __init__(self, provider: LifecycleProvider) -> None:
        self.provider = provider
        self.settings = SimpleNamespace(
            default_provider="gemini",
        )

    def create(self, provider_name: str) -> LifecycleProvider:
        return self.provider


class FakePromptBuilder:
    def build(self, messages):
        return messages


@pytest.mark.asyncio
async def test_closing_service_stream_closes_provider_stream() -> None:
    provider = LifecycleProvider()

    service = StreamingService(
        provider_factory=FakeProviderFactory(provider),
        prompt_builder=FakePromptBuilder(),
    )

    request = ChatCompletionInput(
        messages=(
            {
                "role": "user",
                "content": "Hello",
            },
        ),
    )

    stream = service.stream(request)

    first_chunk = await anext(stream)

    assert first_chunk.content == "First chunk"
    assert provider.stream_closed is False

    await stream.aclose()

    assert provider.stream_closed is True


class LifecycleStreamingService:
    def __init__(self) -> None:
        self.stream_closed = False

    async def stream(
        self,
        request: ChatCompletionInput,
    ) -> AsyncIterator[ChatCompletionStreamChunk]:
        try:
            yield ChatCompletionStreamChunk(
                content="First chunk",
                provider="gemini",
                model="gemini-test",
            )

            yield ChatCompletionStreamChunk(
                content="Second chunk",
                provider="gemini",
                model="gemini-test",
            )
        finally:
            self.stream_closed = True


@pytest.mark.asyncio
async def test_closing_sse_generator_closes_service_stream() -> None:
    streaming_service = LifecycleStreamingService()

    request = ChatCompletionInput(
        messages=(
            {
                "role": "user",
                "content": "Hello",
            },
        ),
    )

    event_stream = _stream_chat_events(
        streaming_service=streaming_service,
        request=request,
    )

    first_event = await anext(event_stream)

    assert "event: chunk" in first_event
    assert streaming_service.stream_closed is False

    await event_stream.aclose()

    assert streaming_service.stream_closed is True
