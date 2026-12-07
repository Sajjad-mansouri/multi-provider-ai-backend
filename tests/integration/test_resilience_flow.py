from collections.abc import AsyncIterator

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.trace import Tracer
from prometheus_client import generate_latest

from multi_provider_ai_backend.core.config import Settings
from multi_provider_ai_backend.core.exceptions import ProviderAPIException
from multi_provider_ai_backend.observability.metrics import MetricsCollector
from multi_provider_ai_backend.prompts.builder import PromptBuilder
from multi_provider_ai_backend.providers.factory import ProviderFactory
from multi_provider_ai_backend.providers.models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionStreamChunk,
    ChatCompletionStreamEvent,
)
from multi_provider_ai_backend.providers.registry import ProviderRegistry
from multi_provider_ai_backend.resilience.circuit_breaker import (
    CircuitBreakerPolicy,
)
from multi_provider_ai_backend.resilience.circuit_breaker_registry import (
    CircuitBreakerRegistry,
)
from multi_provider_ai_backend.resilience.fallback import (
    ProviderFallbackExecutor,
)
from multi_provider_ai_backend.resilience.retry import (
    RetryExecutor,
    RetryPolicy,
)
from multi_provider_ai_backend.schemas.chat import ChatCompletionInput
from multi_provider_ai_backend.services.chat import ChatService
from multi_provider_ai_backend.services.streaming import StreamingService


class FakeProvider:
    def __init__(
        self,
        provider_name: str,
        outcomes: list[ChatCompletionResponse | Exception] | None = None,
    ) -> None:
        self.provider_name = provider_name
        self.model = f"fake-{provider_name}-model"
        self.outcomes = list(outcomes or [])
        self.attempts = 0

    async def generate(
        self,
        request: ChatCompletionRequest,
    ) -> ChatCompletionResponse:
        self.attempts += 1

        if self.outcomes:
            outcome = self.outcomes.pop(0)

            if isinstance(outcome, Exception):
                raise outcome

            return outcome

        return ChatCompletionResponse(
            content=f"Response from {self.provider_name}",
            provider=self.provider_name,
            model=self.model,
        )


class FakeStreamingProvider(FakeProvider):
    async def stream(
        self,
        request: ChatCompletionRequest,
    ) -> AsyncIterator[ChatCompletionStreamEvent]:
        yield ChatCompletionStreamChunk(
            content="Hello",
            provider=self.provider_name,
            model=self.model,
        )

        yield ChatCompletionStreamChunk(
            content=" from streaming",
            provider=self.provider_name,
            model=self.model,
        )


async def no_sleep(delay: float) -> None:
    pass


def create_chat_service(
    primary_provider: FakeProvider,
    fallback_provider: FakeProvider,
    retry_max_attempts: int = 2,
    circuit_failure_threshold: int = 5,
    metrics: MetricsCollector | None = None,
    tracer: Tracer | None = None,
) -> ChatService:
    settings = Settings(
        default_provider="gemini",
        provider_fallback_enabled=True,
        _env_file=None,
    )

    provider_registry = ProviderRegistry()
    provider_registry.register("gemini", lambda: primary_provider)
    provider_registry.register("coarena", lambda: fallback_provider)

    provider_factory = ProviderFactory(
        settings=settings,
        registry=provider_registry,
        metrics=metrics,
        tracer=tracer,
    )

    circuit_breaker_registry = CircuitBreakerRegistry(
        providers=("gemini", "coarena"),
        policy=CircuitBreakerPolicy(
            failure_threshold=circuit_failure_threshold,
            recovery_timeout=30.0,
        ),
    )

    retry_executor = RetryExecutor(
        policy=RetryPolicy(
            max_attempts=retry_max_attempts,
            base_delay=0,
            max_delay=0,
        ),
        sleep=no_sleep,
    )

    return ChatService(
        provider_factory=provider_factory,
        prompt_builder=PromptBuilder(),
        retry_executor=retry_executor,
        circuit_breaker_registry=circuit_breaker_registry,
        fallback_executor=ProviderFallbackExecutor(
            enabled=settings.provider_fallback_enabled,
        ),
        tracer=tracer,
    )


def create_streaming_service(
    provider: FakeStreamingProvider,
    metrics: MetricsCollector,
) -> StreamingService:
    settings = Settings(
        default_provider="gemini",
        _env_file=None,
    )

    provider_registry = ProviderRegistry()
    provider_registry.register("gemini", lambda: provider)

    provider_factory = ProviderFactory(
        settings=settings,
        registry=provider_registry,
        metrics=metrics,
    )

    return StreamingService(
        provider_factory=provider_factory,
        prompt_builder=PromptBuilder(),
    )


def create_chat_request(
    provider: str | None = None,
) -> ChatCompletionInput:
    return ChatCompletionInput(
        provider=provider,
        messages=(
            {
                "role": "user",
                "content": "Hello",
            },
        ),
    )


def get_metrics_output(metrics: MetricsCollector) -> str:
    return generate_latest(metrics.registry).decode()


@pytest.mark.asyncio
async def test_retry_exhaustion_triggers_provider_fallback() -> None:
    primary_provider = FakeProvider(
        provider_name="gemini",
        outcomes=[
            ProviderAPIException(
                provider="gemini",
                retryable=True,
            ),
            ProviderAPIException(
                provider="gemini",
                retryable=True,
            ),
        ],
    )

    fallback_provider = FakeProvider(provider_name="coarena")

    service = create_chat_service(
        primary_provider=primary_provider,
        fallback_provider=fallback_provider,
        retry_max_attempts=2,
    )

    result = await service.complete(create_chat_request())

    assert result.provider == "coarena"
    assert result.content == "Response from coarena"
    assert primary_provider.attempts == 2
    assert fallback_provider.attempts == 1


@pytest.mark.asyncio
async def test_explicit_provider_selection_disables_fallback() -> None:
    primary_provider = FakeProvider(
        provider_name="gemini",
        outcomes=[
            ProviderAPIException(
                provider="gemini",
                retryable=True,
            ),
            ProviderAPIException(
                provider="gemini",
                retryable=True,
            ),
        ],
    )

    fallback_provider = FakeProvider(provider_name="coarena")

    service = create_chat_service(
        primary_provider=primary_provider,
        fallback_provider=fallback_provider,
        retry_max_attempts=2,
    )

    with pytest.raises(ProviderAPIException):
        await service.complete(create_chat_request(provider="gemini"))

    assert primary_provider.attempts == 2
    assert fallback_provider.attempts == 0


@pytest.mark.asyncio
async def test_open_circuit_breaker_triggers_fallback_without_retrying_primary() -> None:
    primary_provider = FakeProvider(
        provider_name="gemini",
        outcomes=[
            ProviderAPIException(
                provider="gemini",
                retryable=True,
            ),
        ],
    )

    fallback_provider = FakeProvider(provider_name="coarena")

    service = create_chat_service(
        primary_provider=primary_provider,
        fallback_provider=fallback_provider,
        retry_max_attempts=1,
        circuit_failure_threshold=1,
    )

    first_result = await service.complete(create_chat_request())

    assert first_result.provider == "coarena"
    assert primary_provider.attempts == 1
    assert fallback_provider.attempts == 1

    second_result = await service.complete(create_chat_request())

    assert second_result.provider == "coarena"
    assert primary_provider.attempts == 1
    assert fallback_provider.attempts == 2


@pytest.mark.asyncio
async def test_retry_and_fallback_record_provider_metrics() -> None:
    metrics = MetricsCollector()

    primary_provider = FakeProvider(
        provider_name="gemini",
        outcomes=[
            ProviderAPIException(
                provider="gemini",
                retryable=True,
            ),
            ProviderAPIException(
                provider="gemini",
                retryable=True,
            ),
        ],
    )

    fallback_provider = FakeProvider(
        provider_name="coarena",
    )

    service = create_chat_service(
        primary_provider=primary_provider,
        fallback_provider=fallback_provider,
        retry_max_attempts=2,
        metrics=metrics,
    )

    result = await service.complete(create_chat_request())

    assert result.provider == "coarena"
    assert primary_provider.attempts == 2
    assert fallback_provider.attempts == 1

    output = get_metrics_output(metrics)

    assert (
        'provider_requests_total{model="fake-gemini-model",provider="gemini",status="error"} 2.0'
    ) in output

    assert (
        "provider_requests_total"
        '{model="fake-coarena-model",provider="coarena",status="success"} 1.0'
    ) in output

    assert (
        'provider_request_duration_seconds_count{model="fake-gemini-model",provider="gemini"} 2.0'
    ) in output

    assert (
        'provider_request_duration_seconds_count{model="fake-coarena-model",provider="coarena"} 1.0'
    ) in output


@pytest.mark.asyncio
async def test_explicit_provider_failure_records_metrics_without_fallback() -> None:
    metrics = MetricsCollector()

    primary_provider = FakeProvider(
        provider_name="gemini",
        outcomes=[
            ProviderAPIException(
                provider="gemini",
                retryable=True,
            ),
            ProviderAPIException(
                provider="gemini",
                retryable=True,
            ),
        ],
    )

    fallback_provider = FakeProvider(
        provider_name="coarena",
    )

    service = create_chat_service(
        primary_provider=primary_provider,
        fallback_provider=fallback_provider,
        retry_max_attempts=2,
        metrics=metrics,
    )

    with pytest.raises(ProviderAPIException):
        await service.complete(
            create_chat_request(provider="gemini"),
        )

    assert primary_provider.attempts == 2
    assert fallback_provider.attempts == 0

    output = get_metrics_output(metrics)

    assert (
        'provider_requests_total{model="fake-gemini-model",provider="gemini",status="error"} 2.0'
    ) in output

    assert (
        "provider_requests_total"
        '{model="fake-coarena-model",provider="coarena",status="success"} 0.0'
    ) not in output


@pytest.mark.asyncio
async def test_streaming_completion_records_provider_metrics() -> None:
    metrics = MetricsCollector()
    provider = FakeStreamingProvider(provider_name="gemini")

    service = create_streaming_service(
        provider=provider,
        metrics=metrics,
    )

    events = [event async for event in service.stream(create_chat_request())]

    assert len(events) == 2
    assert events[0].content == "Hello"
    assert events[1].content == " from streaming"

    output = get_metrics_output(metrics)

    assert (
        'provider_requests_total{model="fake-gemini-model",provider="gemini",status="success"} 1.0'
    ) in output

    assert (
        'provider_request_duration_seconds_count{model="fake-gemini-model",provider="gemini"} 1.0'
    ) in output


@pytest.mark.asyncio
async def test_early_stream_close_records_provider_early_close_metrics() -> None:
    metrics = MetricsCollector()
    provider = FakeStreamingProvider(provider_name="gemini")

    service = create_streaming_service(
        provider=provider,
        metrics=metrics,
    )

    stream = service.stream(create_chat_request())

    first_event = await anext(stream)

    assert first_event.content == "Hello"

    await stream.aclose()

    output = get_metrics_output(metrics)

    assert (
        "provider_requests_total"
        '{model="fake-gemini-model",provider="gemini",status="early_close"} 1.0'
    ) in output

    assert (
        'provider_request_duration_seconds_count{model="fake-gemini-model",provider="gemini"} 1.0'
    ) in output

    assert (
        "llm_stream_requests_total"
        '{model="fake-gemini-model",provider="gemini",status="early_close"} 1.0'
    ) in output

    assert (
        'llm_stream_early_closes_total{model="fake-gemini-model",provider="gemini"} 1.0'
    ) in output


@pytest.mark.asyncio
async def test_trace_context_propagates_through_retry_and_fallback() -> None:
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()

    tracer_provider.add_span_processor(
        SimpleSpanProcessor(exporter),
    )

    tracer = tracer_provider.get_tracer(
        "multi_provider_ai_backend.tests.resilience",
    )

    primary_provider = FakeProvider(
        provider_name="gemini",
        outcomes=[
            ProviderAPIException(
                provider="gemini",
                retryable=True,
            ),
            ProviderAPIException(
                provider="gemini",
                retryable=True,
            ),
        ],
    )

    fallback_provider = FakeProvider(
        provider_name="coarena",
    )

    service = create_chat_service(
        primary_provider=primary_provider,
        fallback_provider=fallback_provider,
        retry_max_attempts=2,
        tracer=tracer,
    )

    try:
        result = await service.complete(create_chat_request())

        assert result.provider == "coarena"
        assert primary_provider.attempts == 2
        assert fallback_provider.attempts == 1

        spans = exporter.get_finished_spans()

        chat_spans = [span for span in spans if span.name == "chat.complete"]

        provider_spans = [span for span in spans if span.name == "provider.generate"]

        assert len(chat_spans) == 1
        assert len(provider_spans) == 3

        chat_span = chat_spans[0]

        assert chat_span.parent is None

        assert all(span.context.trace_id == chat_span.context.trace_id for span in provider_spans)

        assert all(
            span.parent is not None and span.parent.span_id == chat_span.context.span_id
            for span in provider_spans
        )

        provider_names = [span.attributes["app.llm.provider"] for span in provider_spans]

        assert provider_names.count("gemini") == 2
        assert provider_names.count("coarena") == 1

        assert len({span.context.span_id for span in spans}) == 4

    finally:
        tracer_provider.shutdown()
