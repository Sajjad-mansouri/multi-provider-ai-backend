from collections.abc import AsyncIterator

import pytest
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.trace import StatusCode

from multi_provider_ai_backend.providers.base import BaseLLMProvider
from multi_provider_ai_backend.providers.models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionStreamChunk,
    ChatCompletionStreamEvent,
)
from multi_provider_ai_backend.providers.tracing import TracingLLMProvider


class FakeProvider(BaseLLMProvider):
    def __init__(
        self,
        model: str = "fake-model",
        should_fail: bool = False,
        stream_should_fail: bool = False,
    ) -> None:
        super().__init__(model=model)

        self.should_fail = should_fail
        self.stream_should_fail = stream_should_fail
        self.stream_closed = False

    @property
    def provider_name(self) -> str:
        return "fake-provider"

    async def generate(
        self,
        request: ChatCompletionRequest,
    ) -> ChatCompletionResponse:
        if self.should_fail:
            raise RuntimeError("Provider generation failed")

        return ChatCompletionResponse(
            content="Fake response",
            provider=self.provider_name,
            model=self.model,
        )

    def stream(
        self,
        request: ChatCompletionRequest,
    ) -> AsyncIterator[ChatCompletionStreamEvent]:
        return self._stream()

    async def _stream(self) -> AsyncIterator[ChatCompletionStreamEvent]:
        try:
            yield ChatCompletionStreamChunk(
                content="Hello",
                provider=self.provider_name,
                model=self.model,
            )

            if self.stream_should_fail:
                raise RuntimeError("Provider streaming failed")

            yield ChatCompletionStreamChunk(
                content=" World",
                provider=self.provider_name,
                model=self.model,
            )
        finally:
            self.stream_closed = True


def create_tracing_provider(
    provider: BaseLLMProvider,
) -> tuple[TracingLLMProvider, TracerProvider, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()

    tracer_provider.add_span_processor(
        SimpleSpanProcessor(exporter),
    )

    tracer = tracer_provider.get_tracer(
        "tests.providers.tracing",
    )

    tracing_provider = TracingLLMProvider(
        provider=provider,
        tracer=tracer,
    )

    return tracing_provider, tracer_provider, exporter


def create_test_request() -> ChatCompletionRequest:
    return ChatCompletionRequest(
        messages=(
            {
                "role": "user",
                "content": "Hello",
            },
        ),
    )


def assert_span_duration(span: ReadableSpan) -> None:
    duration_ms = span.attributes["app.llm.duration_ms"]

    assert isinstance(duration_ms, float | int)
    assert duration_ms >= 0


@pytest.mark.asyncio
async def test_generate_creates_span_with_provider_attributes() -> None:
    original_provider = FakeProvider()
    provider, tracer_provider, exporter = create_tracing_provider(
        original_provider,
    )

    try:
        response = await provider.generate(create_test_request())

        assert response.content == "Fake response"

        spans = exporter.get_finished_spans()

        assert len(spans) == 1

        span = spans[0]

        assert span.name == "provider.generate"
        assert span.attributes["app.llm.provider"] == "fake-provider"
        assert span.attributes["app.llm.model"] == "fake-model"
        assert span.attributes["app.llm.operation"] == "generate"
        assert span.status.status_code == StatusCode.OK
        assert_span_duration(span)
    finally:
        tracer_provider.shutdown()


@pytest.mark.asyncio
async def test_generate_records_exception_in_span() -> None:
    original_provider = FakeProvider(should_fail=True)
    provider, tracer_provider, exporter = create_tracing_provider(
        original_provider,
    )

    try:
        with pytest.raises(
            RuntimeError,
            match="Provider generation failed",
        ):
            await provider.generate(create_test_request())

        spans = exporter.get_finished_spans()

        assert len(spans) == 1

        span = spans[0]

        assert span.name == "provider.generate"
        assert span.status.status_code == StatusCode.ERROR
        assert_span_duration(span)

        exception_events = [event for event in span.events if event.name == "exception"]

        assert len(exception_events) == 1
    finally:
        tracer_provider.shutdown()


@pytest.mark.asyncio
async def test_stream_creates_span_after_successful_completion() -> None:
    original_provider = FakeProvider()
    provider, tracer_provider, exporter = create_tracing_provider(
        original_provider,
    )

    try:
        events = [event async for event in provider.stream(create_test_request())]

        assert len(events) == 2
        assert original_provider.stream_closed is True

        spans = exporter.get_finished_spans()

        assert len(spans) == 1

        span = spans[0]

        assert span.name == "provider.stream"
        assert span.attributes["app.llm.provider"] == "fake-provider"
        assert span.attributes["app.llm.model"] == "fake-model"
        assert span.attributes["app.llm.operation"] == "stream"
        assert span.status.status_code == StatusCode.OK
        assert_span_duration(span)
    finally:
        tracer_provider.shutdown()


@pytest.mark.asyncio
async def test_stream_records_exception_in_span() -> None:
    original_provider = FakeProvider(stream_should_fail=True)
    provider, tracer_provider, exporter = create_tracing_provider(
        original_provider,
    )

    try:
        with pytest.raises(
            RuntimeError,
            match="Provider streaming failed",
        ):
            async for _ in provider.stream(create_test_request()):
                pass

        assert original_provider.stream_closed is True

        spans = exporter.get_finished_spans()

        assert len(spans) == 1

        span = spans[0]

        assert span.name == "provider.stream"
        assert span.status.status_code == StatusCode.ERROR
        assert_span_duration(span)

        exception_events = [event for event in span.events if event.name == "exception"]

        assert len(exception_events) == 1
    finally:
        tracer_provider.shutdown()


@pytest.mark.asyncio
async def test_closing_stream_closes_provider_and_finishes_span() -> None:
    original_provider = FakeProvider()
    provider, tracer_provider, exporter = create_tracing_provider(
        original_provider,
    )

    try:
        stream = provider.stream(create_test_request())

        first_event = await anext(stream)

        assert first_event.content == "Hello"

        await stream.aclose()

        assert original_provider.stream_closed is True

        spans = exporter.get_finished_spans()

        assert len(spans) == 1

        span = spans[0]

        assert span.name == "provider.stream"
        assert span.status.status_code == StatusCode.UNSET
        assert_span_duration(span)
    finally:
        tracer_provider.shutdown()
