import asyncio
from collections.abc import AsyncIterator

import pytest
from prometheus_client import generate_latest

from multi_provider_ai_backend.observability.metrics import MetricsCollector
from multi_provider_ai_backend.providers.base import BaseLLMProvider
from multi_provider_ai_backend.providers.metrics import MetricsLLMProvider
from multi_provider_ai_backend.providers.models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionStreamChunk,
)


class FakeProvider(BaseLLMProvider):
    def __init__(
        self,
        model: str = "fake-model",
        should_fail: bool = False,
        error: Exception | None = None,
    ) -> None:
        super().__init__(model=model)
        self.should_fail = should_fail
        self.error = error

    @property
    def provider_name(self) -> str:
        return "fake"

    def raise_error(self, message: str) -> None:
        if self.error is not None:
            raise self.error

        if self.should_fail:
            raise RuntimeError(message)

    async def generate(
        self,
        request: ChatCompletionRequest,
    ) -> ChatCompletionResponse:
        self.raise_error("Provider failed")

        return ChatCompletionResponse(
            content="Fake response",
            provider=self.provider_name,
            model=self.model,
        )

    async def stream(
        self,
        request: ChatCompletionRequest,
    ) -> AsyncIterator[ChatCompletionStreamChunk]:
        self.raise_error("Stream failed")

        yield ChatCompletionStreamChunk(
            content="Hello",
            provider=self.provider_name,
            model=self.model,
        )

        yield ChatCompletionStreamChunk(
            content=" World",
            provider=self.provider_name,
            model=self.model,
        )


def create_request() -> ChatCompletionRequest:
    from multi_provider_ai_backend.providers.models import ChatMessage

    return ChatCompletionRequest(
        messages=(
            ChatMessage(
                role="user",
                content="Hello",
            ),
        ),
    )


def get_metrics_output(metrics: MetricsCollector) -> str:
    return generate_latest(metrics.registry).decode()


@pytest.mark.asyncio
async def test_generate_records_success_metrics() -> None:
    metrics = MetricsCollector()
    provider = MetricsLLMProvider(
        provider=FakeProvider(),
        metrics=metrics,
    )

    response = await provider.generate(create_request())

    assert response.content == "Fake response"

    output = get_metrics_output(metrics)

    assert (
        'provider_requests_total{model="fake-model",provider="fake",status="success"} 1.0' in output
    )

    assert (
        'provider_request_duration_seconds_count{model="fake-model",provider="fake"} 1.0' in output
    )

    assert "llm_errors_total{" not in output


@pytest.mark.asyncio
async def test_generate_records_error_metrics() -> None:
    metrics = MetricsCollector()
    provider = MetricsLLMProvider(
        provider=FakeProvider(should_fail=True),
        metrics=metrics,
    )

    with pytest.raises(RuntimeError, match="Provider failed"):
        await provider.generate(create_request())

    output = get_metrics_output(metrics)

    assert (
        'provider_requests_total{model="fake-model",provider="fake",status="error"} 1.0' in output
    )

    assert (
        'llm_errors_total{error_type="unexpected_error",model="fake-model",provider="fake"} 1.0'
        in output
    )


@pytest.mark.asyncio
async def test_generate_records_provider_api_error_type() -> None:
    from multi_provider_ai_backend.core.exceptions import ProviderAPIException

    metrics = MetricsCollector()
    error = ProviderAPIException(
        provider="fake",
        provider_status_code=500,
    )

    provider = MetricsLLMProvider(
        provider=FakeProvider(error=error),
        metrics=metrics,
    )

    with pytest.raises(ProviderAPIException):
        await provider.generate(create_request())

    output = get_metrics_output(metrics)

    assert (
        'llm_errors_total{error_type="provider_api_error",model="fake-model",provider="fake"} 1.0'
        in output
    )


@pytest.mark.asyncio
async def test_stream_records_success_metrics() -> None:
    metrics = MetricsCollector()
    provider = MetricsLLMProvider(
        provider=FakeProvider(),
        metrics=metrics,
    )

    events = [event async for event in provider.stream(create_request())]

    assert len(events) == 2

    output = get_metrics_output(metrics)

    assert (
        'provider_requests_total{model="fake-model",provider="fake",status="success"} 1.0' in output
    )

    assert (
        'provider_request_duration_seconds_count{model="fake-model",provider="fake"} 1.0' in output
    )

    assert "llm_errors_total{" not in output


@pytest.mark.asyncio
async def test_stream_records_error_metrics() -> None:
    metrics = MetricsCollector()
    provider = MetricsLLMProvider(
        provider=FakeProvider(should_fail=True),
        metrics=metrics,
    )

    with pytest.raises(RuntimeError, match="Stream failed"):
        async for _ in provider.stream(create_request()):
            pass

    output = get_metrics_output(metrics)

    assert (
        'provider_requests_total{model="fake-model",provider="fake",status="error"} 1.0' in output
    )

    assert (
        'llm_errors_total{error_type="unexpected_error",model="fake-model",provider="fake"} 1.0'
        in output
    )


@pytest.mark.asyncio
async def test_stream_records_early_close_metrics() -> None:
    metrics = MetricsCollector()
    provider = MetricsLLMProvider(
        provider=FakeProvider(),
        metrics=metrics,
    )

    stream = provider.stream(create_request())

    await anext(stream)
    await stream.aclose()

    output = get_metrics_output(metrics)

    assert (
        'provider_requests_total{model="fake-model",provider="fake",status="early_close"} 1.0'
        in output
    )

    assert (
        'llm_stream_requests_total{model="fake-model",provider="fake",status="early_close"} 1.0'
        in output
    )

    assert 'llm_stream_early_closes_total{model="fake-model",provider="fake"} 1.0' in output

    assert "llm_errors_total{" not in output


@pytest.mark.asyncio
async def test_stream_cancellation_does_not_record_llm_error() -> None:
    started = asyncio.Event()
    never_complete = asyncio.Event()

    class BlockingProvider(FakeProvider):
        async def stream(
            self,
            request: ChatCompletionRequest,
        ) -> AsyncIterator[ChatCompletionStreamChunk]:
            started.set()
            await never_complete.wait()

            yield ChatCompletionStreamChunk(
                content="Unreachable",
                provider=self.provider_name,
                model=self.model,
            )

    metrics = MetricsCollector()
    provider = MetricsLLMProvider(
        provider=BlockingProvider(),
        metrics=metrics,
    )

    async def consume_stream() -> None:
        async for _ in provider.stream(create_request()):
            pass

    task = asyncio.create_task(consume_stream())

    await started.wait()

    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    output = get_metrics_output(metrics)

    assert (
        'provider_requests_total{model="fake-model",provider="fake",status="early_close"} 1.0'
        in output
    )

    assert "llm_errors_total{" not in output


@pytest.mark.asyncio
async def test_metrics_provider_preserves_provider_identity() -> None:
    metrics = MetricsCollector()
    original_provider = FakeProvider(model="custom-model")

    provider = MetricsLLMProvider(
        provider=original_provider,
        metrics=metrics,
    )

    assert provider.provider_name == original_provider.provider_name
    assert provider.model == original_provider.model


@pytest.mark.asyncio
async def test_generate_metrics_accumulate_multiple_requests() -> None:
    metrics = MetricsCollector()
    provider = MetricsLLMProvider(
        provider=FakeProvider(),
        metrics=metrics,
    )

    await provider.generate(create_request())
    await provider.generate(create_request())

    output = get_metrics_output(metrics)

    assert (
        'provider_requests_total{model="fake-model",provider="fake",status="success"} 2.0' in output
    )

    assert (
        'provider_request_duration_seconds_count{model="fake-model",provider="fake"} 2.0' in output
    )


@pytest.mark.asyncio
async def test_provider_metrics_separate_models() -> None:
    metrics = MetricsCollector()

    first_provider = MetricsLLMProvider(
        provider=FakeProvider(model="model-a"),
        metrics=metrics,
    )
    second_provider = MetricsLLMProvider(
        provider=FakeProvider(model="model-b"),
        metrics=metrics,
    )

    await first_provider.generate(create_request())
    await second_provider.generate(create_request())

    output = get_metrics_output(metrics)

    assert 'provider_requests_total{model="model-a",provider="fake",status="success"} 1.0' in output
    assert 'provider_requests_total{model="model-b",provider="fake",status="success"} 1.0' in output


@pytest.mark.asyncio
async def test_generate_records_duration_for_failed_request() -> None:
    metrics = MetricsCollector()
    provider = MetricsLLMProvider(
        provider=FakeProvider(should_fail=True),
        metrics=metrics,
    )

    with pytest.raises(RuntimeError, match="Provider failed"):
        await provider.generate(create_request())

    output = get_metrics_output(metrics)

    assert (
        'provider_request_duration_seconds_count{model="fake-model",provider="fake"} 1.0' in output
    )


@pytest.mark.asyncio
async def test_stream_counts_only_content_chunks() -> None:
    metrics = MetricsCollector()
    provider = MetricsLLMProvider(
        provider=FakeProvider(),
        metrics=metrics,
    )

    async for _ in provider.stream(create_request()):
        pass

    output = get_metrics_output(metrics)

    assert 'llm_stream_chunks_total{model="fake-model",provider="fake"} 2.0' in output


@pytest.mark.asyncio
async def test_stream_records_streaming_success_metrics() -> None:
    metrics = MetricsCollector()
    provider = MetricsLLMProvider(
        provider=FakeProvider(),
        metrics=metrics,
    )

    async for _ in provider.stream(create_request()):
        pass

    output = get_metrics_output(metrics)

    assert (
        'llm_stream_requests_total{model="fake-model",provider="fake",status="success"} 1.0'
        in output
    )

    assert (
        'llm_stream_duration_seconds_count{model="fake-model",provider="fake",status="success"} 1.0'
        in output
    )

    assert 'llm_stream_early_closes_total{model="fake-model",provider="fake"}' not in output


@pytest.mark.asyncio
async def test_stream_records_streaming_error_metrics() -> None:
    metrics = MetricsCollector()
    provider = MetricsLLMProvider(
        provider=FakeProvider(should_fail=True),
        metrics=metrics,
    )

    with pytest.raises(RuntimeError):
        async for _ in provider.stream(create_request()):
            pass

    output = get_metrics_output(metrics)

    assert (
        'llm_stream_requests_total{model="fake-model",provider="fake",status="error"} 1.0' in output
    )

    assert (
        'llm_stream_duration_seconds_count{model="fake-model",provider="fake",status="error"} 1.0'
        in output
    )
