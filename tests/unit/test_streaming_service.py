from collections.abc import AsyncIterator
from types import SimpleNamespace

import pytest

from multi_provider_ai_backend.providers.models import (
    ChatCompletionRequest,
    ChatCompletionStreamChunk,
    ChatCompletionStreamEvent,
    ChatCompletionStreamUsage,
    ChatMessage,
    TokenUsage,
)
from multi_provider_ai_backend.schemas.chat import ChatCompletionInput
from multi_provider_ai_backend.services.streaming import StreamingService


class FakeProvider:
    def __init__(
        self,
        events: list[ChatCompletionStreamEvent],
    ) -> None:
        self.events = events
        self.received_request: ChatCompletionRequest | None = None

    async def stream(
        self,
        request: ChatCompletionRequest,
    ) -> AsyncIterator[ChatCompletionStreamEvent]:
        self.received_request = request

        for event in self.events:
            yield event


class FakeProviderFactory:
    def __init__(
        self,
        providers: dict[str, FakeProvider],
        default_provider: str = "gemini",
    ) -> None:
        self.providers = providers
        self.settings = SimpleNamespace(
            default_provider=default_provider,
        )
        self.created_providers: list[str] = []

    def create(self, provider_name: str) -> FakeProvider:
        self.created_providers.append(provider_name)
        return self.providers[provider_name]


class FakePromptBuilder:
    def __init__(self) -> None:
        self.received_messages: tuple[ChatMessage, ...] | None = None

    def build(
        self,
        messages: tuple[ChatMessage, ...],
    ) -> tuple[ChatMessage, ...]:
        self.received_messages = messages

        return messages


@pytest.fixture
def stream_chunks() -> list[ChatCompletionStreamChunk]:
    return [
        ChatCompletionStreamChunk(
            content="Hello",
            provider="gemini",
            model="gemini-test",
        ),
        ChatCompletionStreamChunk(
            content=" there!",
            provider="gemini",
            model="gemini-test",
        ),
    ]


@pytest.fixture
def streaming_dependencies(
    stream_chunks: list[ChatCompletionStreamChunk],
) -> tuple[FakeProviderFactory, FakePromptBuilder, FakeProvider]:
    provider = FakeProvider(events=stream_chunks)

    provider_factory = FakeProviderFactory(
        providers={
            "gemini": provider,
        },
        default_provider="gemini",
    )

    prompt_builder = FakePromptBuilder()

    return provider_factory, prompt_builder, provider


@pytest.mark.asyncio
async def test_stream_uses_default_provider(
    streaming_dependencies: tuple[
        FakeProviderFactory,
        FakePromptBuilder,
        FakeProvider,
    ],
    stream_chunks: list[ChatCompletionStreamChunk],
) -> None:
    provider_factory, prompt_builder, provider = streaming_dependencies

    service = StreamingService(
        provider_factory=provider_factory,
        prompt_builder=prompt_builder,
    )

    request = ChatCompletionInput(
        messages=(
            {
                "role": "user",
                "content": "Hello",
            },
        ),
    )

    received_chunks = [chunk async for chunk in service.stream(request)]

    assert received_chunks == stream_chunks
    assert provider_factory.created_providers == ["gemini"]

    assert provider.received_request is not None
    assert provider.received_request.messages == (
        ChatMessage(
            role="user",
            content="Hello",
        ),
    )

    assert prompt_builder.received_messages == (
        ChatMessage(
            role="user",
            content="Hello",
        ),
    )


@pytest.mark.asyncio
async def test_stream_uses_explicit_provider(
    stream_chunks: list[ChatCompletionStreamChunk],
) -> None:
    provider = FakeProvider(events=stream_chunks)

    provider_factory = FakeProviderFactory(
        providers={
            "coarena": provider,
        },
        default_provider="gemini",
    )

    prompt_builder = FakePromptBuilder()

    service = StreamingService(
        provider_factory=provider_factory,
        prompt_builder=prompt_builder,
    )

    request = ChatCompletionInput(
        messages=(
            {
                "role": "user",
                "content": "Hello",
            },
        ),
        provider="coarena",
    )

    received_chunks = [chunk async for chunk in service.stream(request)]

    assert received_chunks == stream_chunks
    assert provider_factory.created_providers == ["coarena"]


@pytest.mark.asyncio
async def test_stream_forwards_request_configuration(
    streaming_dependencies: tuple[
        FakeProviderFactory,
        FakePromptBuilder,
        FakeProvider,
    ],
) -> None:
    provider_factory, prompt_builder, provider = streaming_dependencies

    service = StreamingService(
        provider_factory=provider_factory,
        prompt_builder=prompt_builder,
    )

    request = ChatCompletionInput(
        messages=(
            {
                "role": "system",
                "content": "You are a helpful assistant.",
            },
            {
                "role": "user",
                "content": "Explain Python.",
            },
        ),
        temperature=0.7,
        max_tokens=500,
    )

    received_chunks = [chunk async for chunk in service.stream(request)]

    assert received_chunks

    assert provider.received_request is not None
    assert provider.received_request.temperature == 0.7
    assert provider.received_request.max_tokens == 500
    assert provider.received_request.response_format == "text"

    assert prompt_builder.received_messages == (
        ChatMessage(
            role="system",
            content="You are a helpful assistant.",
        ),
        ChatMessage(
            role="user",
            content="Explain Python.",
        ),
    )


@pytest.mark.asyncio
async def test_stream_is_lazy_until_iteration(
    streaming_dependencies: tuple[
        FakeProviderFactory,
        FakePromptBuilder,
        FakeProvider,
    ],
) -> None:
    provider_factory, prompt_builder, _ = streaming_dependencies

    service = StreamingService(
        provider_factory=provider_factory,
        prompt_builder=prompt_builder,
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

    assert provider_factory.created_providers == []
    assert prompt_builder.received_messages is None

    received_chunks = [chunk async for chunk in stream]

    assert received_chunks
    assert provider_factory.created_providers == ["gemini"]
    assert prompt_builder.received_messages is not None


@pytest.mark.asyncio
async def test_stream_propagates_provider_exception(
    streaming_dependencies: tuple[
        FakeProviderFactory,
        FakePromptBuilder,
        FakeProvider,
    ],
) -> None:
    provider_factory, prompt_builder, provider = streaming_dependencies

    async def failing_stream(
        request: ChatCompletionRequest,
    ) -> AsyncIterator[ChatCompletionStreamEvent]:
        provider.received_request = request

        yield ChatCompletionStreamChunk(
            content="Partial response",
            provider="gemini",
            model="gemini-test",
        )

        raise RuntimeError("Provider streaming failed.")

    provider.stream = failing_stream

    service = StreamingService(
        provider_factory=provider_factory,
        prompt_builder=prompt_builder,
    )

    request = ChatCompletionInput(
        messages=(
            {
                "role": "user",
                "content": "Hello",
            },
        ),
    )

    received_chunks: list[ChatCompletionStreamEvent] = []

    with pytest.raises(
        RuntimeError,
        match="Provider streaming failed.",
    ):
        async for chunk in service.stream(request):
            received_chunks.append(chunk)

    assert len(received_chunks) == 1
    assert received_chunks[0].content == "Partial response"


@pytest.mark.asyncio
async def test_stream_forwards_usage_event() -> None:
    usage_event = ChatCompletionStreamUsage(
        provider="gemini",
        model="gemini-test",
        usage=TokenUsage(
            input_tokens=10,
            output_tokens=5,
            total_tokens=15,
        ),
    )

    provider = FakeProvider(events=[usage_event])

    provider_factory = FakeProviderFactory(
        providers={
            "gemini": provider,
        },
    )

    service = StreamingService(
        provider_factory=provider_factory,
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

    events = [event async for event in service.stream(request)]

    assert events == [usage_event]
