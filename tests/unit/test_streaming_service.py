from collections.abc import AsyncIterator
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from multi_provider_ai_backend.providers.models import (
    ChatCompletionRequest,
    ChatCompletionStreamChunk,
    ChatCompletionStreamEvent,
    ChatCompletionStreamUsage,
    ChatMessage,
    TokenUsage,
)
from multi_provider_ai_backend.schemas.chat import (
    ChatCompletionInput,
    ChatCompletionStreamUsageOutput,
)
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

    received_events = [event async for event in service.stream(request)]

    assert received_events == stream_chunks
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

    received_events = [event async for event in service.stream(request)]

    assert received_events == stream_chunks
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

    received_events = [event async for event in service.stream(request)]

    assert received_events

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

    received_events = [event async for event in stream]

    assert received_events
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

    received_events: list[ChatCompletionStreamChunk | ChatCompletionStreamUsageOutput] = []

    with pytest.raises(
        RuntimeError,
        match="Provider streaming failed.",
    ):
        async for event in service.stream(request):
            received_events.append(event)

    assert len(received_events) == 1
    assert isinstance(received_events[0], ChatCompletionStreamChunk)
    assert received_events[0].content == "Partial response"


@pytest.mark.asyncio
async def test_stream_calculates_cost_for_usage_event() -> None:
    usage = TokenUsage(
        input_tokens=10,
        output_tokens=5,
        total_tokens=15,
    )

    usage_event = ChatCompletionStreamUsage(
        provider="gemini",
        model="gemini-test",
        usage=usage,
    )

    provider = FakeProvider(events=[usage_event])

    provider_factory = FakeProviderFactory(
        providers={
            "gemini": provider,
        },
    )

    cost_calculator = Mock()
    cost_calculator.calculate.return_value = Decimal("0.0003")

    service = StreamingService(
        provider_factory=provider_factory,
        prompt_builder=FakePromptBuilder(),
        cost_calculator=cost_calculator,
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

    assert len(events) == 1
    assert isinstance(events[0], ChatCompletionStreamUsageOutput)
    assert events[0].provider == "gemini"
    assert events[0].model == "gemini-test"
    assert events[0].usage == usage
    assert events[0].estimated_cost == Decimal("0.0003")

    cost_calculator.calculate.assert_called_once_with(
        provider="gemini",
        model="gemini-test",
        usage=usage,
    )


@pytest.mark.asyncio
async def test_stream_allows_missing_pricing() -> None:
    usage = TokenUsage(
        input_tokens=10,
        output_tokens=5,
        total_tokens=15,
    )

    usage_event = ChatCompletionStreamUsage(
        provider="gemini",
        model="gemini-test",
        usage=usage,
    )

    provider = FakeProvider(events=[usage_event])

    provider_factory = FakeProviderFactory(
        providers={
            "gemini": provider,
        },
    )

    cost_calculator = Mock()
    cost_calculator.calculate.return_value = None

    service = StreamingService(
        provider_factory=provider_factory,
        prompt_builder=FakePromptBuilder(),
        cost_calculator=cost_calculator,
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

    assert len(events) == 1
    assert isinstance(events[0], ChatCompletionStreamUsageOutput)
    assert events[0].usage == usage
    assert events[0].estimated_cost is None
