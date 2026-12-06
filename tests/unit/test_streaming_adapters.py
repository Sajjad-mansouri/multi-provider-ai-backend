import json

import httpx
import pytest

from multi_provider_ai_backend.core.exceptions import ProviderAPIException
from multi_provider_ai_backend.providers.coarena.adapter import CoarenaProvider
from multi_provider_ai_backend.providers.gemini.adapter import GeminiProvider
from multi_provider_ai_backend.providers.models import (
    ChatCompletionRequest,
    ChatCompletionStreamChunk,
    ChatCompletionStreamUsage,
)
from multi_provider_ai_backend.providers.sse import iter_sse_data


def create_request() -> ChatCompletionRequest:
    return ChatCompletionRequest(
        messages=(
            {
                "role": "user",
                "content": "Say hello.",
            },
        ),
    )


@pytest.mark.asyncio
async def test_iter_sse_data_extracts_data_events() -> None:
    response = httpx.Response(
        200,
        content=(
            b": keep-alive\n"
            b"event: message\n"
            b'data: {"text":"Hello"}\n'
            b"\n"
            b'data: {"text":"World"}\n'
            b"\n"
            b"data: [DONE]\n"
            b"\n"
        ),
    )

    events = [event async for event in iter_sse_data(response)]

    assert events == [
        '{"text":"Hello"}',
        '{"text":"World"}',
        "[DONE]",
    ]


@pytest.mark.asyncio
async def test_gemini_stream_returns_text_chunks() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path.endswith(":streamGenerateContent")
        assert request.url.params["alt"] == "sse"
        assert request.headers["x-goog-api-key"] == "test-api-key"

        payload = json.loads(request.content)
        assert payload["contents"][0]["parts"][0]["text"] == "Say hello."

        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=(
                b'data: {"candidates":[{"content":{"parts":[{"text":"Hello"}]}}]}\n\n'
                b'data: {"candidates":[{"content":{"parts":[{"text":" world"}]}}]}\n\n'
                b"data: [DONE]\n\n"
            ),
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
    ) as client:
        provider = GeminiProvider(
            api_key="test-api-key",
            model="gemini-test-model",
            http_client=client,
        )

        events = [event async for event in provider.stream(create_request())]

    assert [event.content for event in events] == ["Hello", " world"]
    assert all(isinstance(event, ChatCompletionStreamChunk) for event in events)
    assert all(event.provider == "gemini" for event in events)
    assert all(event.model == "gemini-test-model" for event in events)


@pytest.mark.asyncio
async def test_gemini_stream_extracts_usage_event() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=(
                b'data: {"candidates":[{"content":{"parts":[{"text":"Hello"}]}}]}\n\n'
                b'data: {"usageMetadata":{"promptTokenCount":10,'
                b'"candidatesTokenCount":5,"thoughtsTokenCount":2,'
                b'"totalTokenCount":17,"cachedContentTokenCount":3}}\n\n'
                b"data: [DONE]\n\n"
            ),
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
    ) as client:
        provider = GeminiProvider(
            api_key="test-api-key",
            model="gemini-test-model",
            http_client=client,
        )

        events = [event async for event in provider.stream(create_request())]

    assert len(events) == 2

    chunk, usage_event = events

    assert isinstance(chunk, ChatCompletionStreamChunk)
    assert chunk.content == "Hello"

    assert isinstance(usage_event, ChatCompletionStreamUsage)
    assert usage_event.provider == "gemini"
    assert usage_event.model == "gemini-test-model"
    assert usage_event.usage.input_tokens == 10
    assert usage_event.usage.output_tokens == 7
    assert usage_event.usage.total_tokens == 17
    assert usage_event.usage.cached_input_tokens == 3


@pytest.mark.asyncio
async def test_coarena_stream_returns_text_chunks() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/api/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer test-api-key"

        payload = json.loads(request.content)
        assert payload["stream"] is True
        assert payload["model"] == "coarena-test-model"

        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=(
                b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
                b'data: {"choices":[{"delta":{"content":" world"}}]}\n\n'
                b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                b"data: [DONE]\n\n"
            ),
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
    ) as client:
        provider = CoarenaProvider(
            api_key="test-api-key",
            model="coarena-test-model",
            http_client=client,
        )

        events = [event async for event in provider.stream(create_request())]

    assert [event.content for event in events] == ["Hello", " world"]
    assert all(isinstance(event, ChatCompletionStreamChunk) for event in events)
    assert all(event.provider == "coarena" for event in events)
    assert all(event.model == "coarena-test-model" for event in events)


@pytest.mark.asyncio
async def test_coarena_stream_extracts_usage_event() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=(
                b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
                b'data: {"choices":[],"usage":{"prompt_tokens":10,'
                b'"completion_tokens":5,"total_tokens":15,'
                b'"prompt_tokens_details":{"cached_tokens":2}}}\n\n'
                b"data: [DONE]\n\n"
            ),
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
    ) as client:
        provider = CoarenaProvider(
            api_key="test-api-key",
            model="coarena-test-model",
            http_client=client,
        )

        events = [event async for event in provider.stream(create_request())]

    assert len(events) == 2

    chunk, usage_event = events

    assert isinstance(chunk, ChatCompletionStreamChunk)
    assert chunk.content == "Hello"

    assert isinstance(usage_event, ChatCompletionStreamUsage)
    assert usage_event.provider == "coarena"
    assert usage_event.model == "coarena-test-model"
    assert usage_event.usage.input_tokens == 10
    assert usage_event.usage.output_tokens == 5
    assert usage_event.usage.total_tokens == 15
    assert usage_event.usage.cached_input_tokens == 2


@pytest.mark.asyncio
async def test_gemini_stream_does_not_emit_usage_when_unavailable() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=(
                b'data: {"candidates":[{"content":{"parts":[{"text":"Hello"}]}}]}\n\n'
                b"data: [DONE]\n\n"
            ),
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
    ) as client:
        provider = GeminiProvider(
            api_key="test-api-key",
            model="gemini-test-model",
            http_client=client,
        )

        events = [event async for event in provider.stream(create_request())]

    assert len(events) == 1
    assert isinstance(events[0], ChatCompletionStreamChunk)


@pytest.mark.asyncio
async def test_coarena_stream_does_not_emit_usage_when_unavailable() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=(b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\ndata: [DONE]\n\n'),
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
    ) as client:
        provider = CoarenaProvider(
            api_key="test-api-key",
            model="coarena-test-model",
            http_client=client,
        )

        events = [event async for event in provider.stream(create_request())]

    assert len(events) == 1
    assert isinstance(events[0], ChatCompletionStreamChunk)


@pytest.mark.asyncio
async def test_gemini_stream_rejects_invalid_json_event() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=b"data: {invalid-json}\n\n",
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
    ) as client:
        provider = GeminiProvider(
            api_key="test-api-key",
            model="gemini-test-model",
            http_client=client,
        )

        with pytest.raises(ProviderAPIException):
            async for _ in provider.stream(create_request()):
                pass


@pytest.mark.asyncio
async def test_coarena_stream_rejects_invalid_json_event() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=b"data: {invalid-json}\n\n",
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
    ) as client:
        provider = CoarenaProvider(
            api_key="test-api-key",
            model="coarena-test-model",
            http_client=client,
        )

        with pytest.raises(ProviderAPIException):
            async for _ in provider.stream(create_request()):
                pass


@pytest.mark.asyncio
async def test_gemini_stream_maps_http_error() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            json={"error": {"message": "Rate limit exceeded"}},
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
    ) as client:
        provider = GeminiProvider(
            api_key="test-api-key",
            model="gemini-test-model",
            http_client=client,
        )

        with pytest.raises(ProviderAPIException) as exc_info:
            async for _ in provider.stream(create_request()):
                pass

    assert exc_info.value.provider_status_code == 429


@pytest.mark.asyncio
async def test_coarena_stream_maps_http_error() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            headers={"Retry-After": "5"},
            json={"error": {"message": "Rate limit exceeded"}},
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
    ) as client:
        provider = CoarenaProvider(
            api_key="test-api-key",
            model="coarena-test-model",
            http_client=client,
        )

        with pytest.raises(ProviderAPIException) as exc_info:
            async for _ in provider.stream(create_request()):
                pass

    assert exc_info.value.provider_status_code == 429
    assert exc_info.value.retry_after == "5"
