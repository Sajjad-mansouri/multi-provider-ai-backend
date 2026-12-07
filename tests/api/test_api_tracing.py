from collections.abc import AsyncIterator

from fastapi.testclient import TestClient
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.trace import SpanKind, StatusCode

from multi_provider_ai_backend.core.config import Settings
from multi_provider_ai_backend.dependencies.chat import get_chat_service
from multi_provider_ai_backend.dependencies.streaming import get_streaming_service
from multi_provider_ai_backend.main import create_app
from multi_provider_ai_backend.prompts.builder import PromptBuilder
from multi_provider_ai_backend.providers.base import BaseLLMProvider
from multi_provider_ai_backend.providers.factory import ProviderFactory
from multi_provider_ai_backend.providers.models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionStreamChunk,
    ChatCompletionStreamEvent,
)
from multi_provider_ai_backend.providers.registry import ProviderRegistry
from multi_provider_ai_backend.services.chat import ChatService
from multi_provider_ai_backend.services.streaming import StreamingService


class TracingTestProvider(BaseLLMProvider):
    def __init__(
        self,
        model: str,
        stream_should_fail: bool = False,
    ) -> None:
        super().__init__(model=model)

        self.stream_should_fail = stream_should_fail
        self.stream_closed = False

    @property
    def provider_name(self) -> str:
        return "gemini"

    async def generate(
        self,
        request: ChatCompletionRequest,
    ) -> ChatCompletionResponse:
        return ChatCompletionResponse(
            content="Hello from tracing test provider",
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
                raise RuntimeError("Test streaming failure")

            yield ChatCompletionStreamChunk(
                content=" from streaming provider",
                provider=self.provider_name,
                model=self.model,
            )
        finally:
            self.stream_closed = True


def create_test_provider_factory(
    settings: Settings,
    tracer,
    stream_should_fail: bool = False,
) -> ProviderFactory:
    registry = ProviderRegistry()

    registry.register(
        "gemini",
        lambda: TracingTestProvider(
            model="fake-gemini-model",
            stream_should_fail=stream_should_fail,
        ),
    )

    return ProviderFactory(
        settings=settings,
        registry=registry,
        tracer=tracer,
    )


def assert_span_duration(span) -> None:
    duration_ms = span.attributes["app.llm.duration_ms"]

    assert isinstance(duration_ms, int | float)
    assert duration_ms >= 0


def test_fastapi_request_creates_server_span() -> None:
    settings = Settings(
        environment="testing",
        tracing_service_name="test-ai-backend",
        _env_file=None,
    )

    app = create_app(settings=settings)

    exporter = InMemorySpanExporter()
    processor = SimpleSpanProcessor(exporter)

    app.state.tracing.provider.add_span_processor(processor)

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200

    finished_spans = exporter.get_finished_spans()

    server_spans = [span for span in finished_spans if span.kind == SpanKind.SERVER]

    assert len(server_spans) == 1

    span = server_spans[0]

    assert "/health" in span.name
    assert span.context.trace_id != 0
    assert span.context.span_id != 0
    assert span.resource.attributes["service.name"] == "test-ai-backend"


def test_fastapi_instrumentation_records_http_attributes() -> None:
    settings = Settings(
        environment="testing",
        _env_file=None,
    )

    app = create_app(settings=settings)

    exporter = InMemorySpanExporter()
    processor = SimpleSpanProcessor(exporter)

    app.state.tracing.provider.add_span_processor(processor)

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200

    server_spans = [span for span in exporter.get_finished_spans() if span.kind == SpanKind.SERVER]

    assert len(server_spans) == 1

    span = server_spans[0]
    attributes = span.attributes

    assert (attributes.get("http.request.method") or attributes.get("http.method")) == "GET"

    assert (
        attributes.get("http.response.status_code") or attributes.get("http.status_code")
    ) == 200


def test_trace_context_propagates_from_http_to_chat_service_and_provider() -> None:
    settings = Settings(
        environment="testing",
        default_provider="gemini",
        tracing_service_name="test-ai-backend",
        _env_file=None,
    )

    app = create_app(settings=settings)

    exporter = InMemorySpanExporter()
    processor = SimpleSpanProcessor(exporter)

    app.state.tracing.provider.add_span_processor(processor)

    tracer = app.state.tracing.get_tracer(
        "multi_provider_ai_backend.providers",
    )

    provider_factory = create_test_provider_factory(
        settings=settings,
        tracer=tracer,
    )

    chat_service = ChatService(
        provider_factory=provider_factory,
        prompt_builder=PromptBuilder(),
        tracer=tracer,
    )

    app.dependency_overrides[get_chat_service] = lambda: chat_service

    trace_id = "4bf92f3577b34da6a3ce929d0e0e4736"
    parent_span_id = "00f067aa0ba902b7"

    traceparent = f"00-{trace_id}-{parent_span_id}-01"

    with TestClient(app) as client:
        response = client.post(
            "/chat/completions",
            headers={
                "traceparent": traceparent,
            },
            json={
                "messages": [
                    {
                        "role": "user",
                        "content": "Hello",
                    }
                ],
                "provider": "gemini",
            },
        )

    assert response.status_code == 200
    assert response.json()["content"] == "Hello from tracing test provider"

    finished_spans = exporter.get_finished_spans()

    server_spans = [span for span in finished_spans if span.kind == SpanKind.SERVER]
    chat_spans = [span for span in finished_spans if span.name == "chat.complete"]
    provider_spans = [span for span in finished_spans if span.name == "provider.generate"]

    assert len(server_spans) == 1
    assert len(chat_spans) == 1
    assert len(provider_spans) == 1

    server_span = server_spans[0]
    chat_span = chat_spans[0]
    provider_span = provider_spans[0]

    expected_trace_id = int(trace_id, 16)
    expected_parent_span_id = int(parent_span_id, 16)

    assert server_span.context.trace_id == expected_trace_id
    assert server_span.parent is not None
    assert server_span.parent.span_id == expected_parent_span_id

    assert chat_span.context.trace_id == expected_trace_id
    assert chat_span.parent is not None
    assert chat_span.parent.span_id == server_span.context.span_id

    assert provider_span.context.trace_id == expected_trace_id
    assert provider_span.parent is not None
    assert provider_span.parent.span_id == chat_span.context.span_id

    assert (
        len(
            {
                server_span.context.span_id,
                chat_span.context.span_id,
                provider_span.context.span_id,
            }
        )
        == 3
    )

    assert_span_duration(chat_span)
    assert_span_duration(provider_span)


def test_streaming_trace_propagates_from_http_to_provider() -> None:
    settings = Settings(
        environment="testing",
        default_provider="gemini",
        tracing_service_name="test-ai-backend",
        _env_file=None,
    )

    app = create_app(settings=settings)

    exporter = InMemorySpanExporter()
    processor = SimpleSpanProcessor(exporter)

    app.state.tracing.provider.add_span_processor(processor)

    tracer = app.state.tracing.get_tracer(
        "multi_provider_ai_backend.providers",
    )

    provider_factory = create_test_provider_factory(
        settings=settings,
        tracer=tracer,
    )

    streaming_service = StreamingService(
        provider_factory=provider_factory,
        prompt_builder=PromptBuilder(),
    )

    app.dependency_overrides[get_streaming_service] = lambda: streaming_service

    with TestClient(app) as client:
        response = client.post(
            "/chat/completions/stream",
            json={
                "messages": [
                    {
                        "role": "user",
                        "content": "Hello",
                    }
                ],
                "provider": "gemini",
            },
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")

    assert "event: chunk" in response.text
    assert "Hello" in response.text
    assert "event: done" in response.text

    finished_spans = exporter.get_finished_spans()

    server_spans = [span for span in finished_spans if span.kind == SpanKind.SERVER]
    provider_spans = [span for span in finished_spans if span.name == "provider.stream"]

    assert len(server_spans) == 1
    assert len(provider_spans) == 1

    server_span = server_spans[0]
    provider_span = provider_spans[0]

    assert provider_span.context.trace_id == server_span.context.trace_id
    assert provider_span.parent is not None
    assert provider_span.parent.span_id == server_span.context.span_id

    assert provider_span.status.status_code == StatusCode.OK
    assert_span_duration(provider_span)


def test_streaming_trace_records_provider_error() -> None:
    settings = Settings(
        environment="testing",
        default_provider="gemini",
        tracing_service_name="test-ai-backend",
        _env_file=None,
    )

    app = create_app(settings=settings)

    exporter = InMemorySpanExporter()
    processor = SimpleSpanProcessor(exporter)

    app.state.tracing.provider.add_span_processor(processor)

    tracer = app.state.tracing.get_tracer(
        "multi_provider_ai_backend.providers",
    )

    provider_factory = create_test_provider_factory(
        settings=settings,
        tracer=tracer,
        stream_should_fail=True,
    )

    streaming_service = StreamingService(
        provider_factory=provider_factory,
        prompt_builder=PromptBuilder(),
    )

    app.dependency_overrides[get_streaming_service] = lambda: streaming_service

    with TestClient(app) as client:
        response = client.post(
            "/chat/completions/stream",
            json={
                "messages": [
                    {
                        "role": "user",
                        "content": "Hello",
                    }
                ],
                "provider": "gemini",
            },
        )

    assert response.status_code == 200
    assert "event: chunk" in response.text
    assert "event: error" in response.text
    assert "INTERNAL_STREAM_ERROR" in response.text

    finished_spans = exporter.get_finished_spans()

    provider_spans = [span for span in finished_spans if span.name == "provider.stream"]

    assert len(provider_spans) == 1

    span = provider_spans[0]

    assert span.status.status_code == StatusCode.ERROR
    assert_span_duration(span)

    exception_events = [event for event in span.events if event.name == "exception"]

    assert len(exception_events) == 1
