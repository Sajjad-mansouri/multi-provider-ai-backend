from collections.abc import AsyncIterator

import pytest
from pydantic import ValidationError

from multi_provider_ai_backend.providers.base import BaseLLMProvider
from multi_provider_ai_backend.providers.models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionStreamChunk,
)


class FakeStreamingProvider(BaseLLMProvider):
    @property
    def provider_name(self) -> str:
        return "fake"

    async def generate(
        self,
        request: ChatCompletionRequest,
    ) -> ChatCompletionResponse:
        return ChatCompletionResponse(
            content="Complete response",
            provider=self.provider_name,
            model=self.model,
        )

    async def _generate_chunks(
        self,
    ) -> AsyncIterator[ChatCompletionStreamChunk]:
        chunks = (
            "Hello",
            " ",
            "World",
        )

        for content in chunks:
            yield ChatCompletionStreamChunk(
                content=content,
                provider=self.provider_name,
                model=self.model,
            )

    def stream(
        self,
        request: ChatCompletionRequest,
    ) -> AsyncIterator[ChatCompletionStreamChunk]:
        return self._generate_chunks()


def test_stream_chunk_model_accepts_valid_data() -> None:
    chunk = ChatCompletionStreamChunk(
        content="Hello",
        provider="gemini",
        model="gemini-model",
    )

    assert chunk.content == "Hello"
    assert chunk.provider == "gemini"
    assert chunk.model == "gemini-model"


def test_stream_chunk_model_rejects_empty_provider() -> None:
    with pytest.raises(ValidationError):
        ChatCompletionStreamChunk(
            content="Hello",
            provider="",
            model="gemini-model",
        )


def test_stream_chunk_model_rejects_empty_model() -> None:
    with pytest.raises(ValidationError):
        ChatCompletionStreamChunk(
            content="Hello",
            provider="gemini",
            model="",
        )


def test_stream_chunk_model_rejects_extra_fields() -> None:
    with pytest.raises(ValidationError):
        ChatCompletionStreamChunk(
            content="Hello",
            provider="gemini",
            model="gemini-model",
            extra_field="unexpected",
        )


def test_stream_chunk_model_is_immutable() -> None:
    chunk = ChatCompletionStreamChunk(
        content="Hello",
        provider="gemini",
        model="gemini-model",
    )

    with pytest.raises(ValidationError):
        chunk.content = "Changed"


@pytest.mark.asyncio
async def test_provider_stream_returns_async_chunks() -> None:
    provider = FakeStreamingProvider(model="fake-model")
    request = ChatCompletionRequest(
        messages=(
            {
                "role": "user",
                "content": "Say hello.",
            },
        ),
    )

    received_chunks = [chunk async for chunk in provider.stream(request)]

    assert [chunk.content for chunk in received_chunks] == [
        "Hello",
        " ",
        "World",
    ]

    assert all(chunk.provider == "fake" for chunk in received_chunks)
    assert all(chunk.model == "fake-model" for chunk in received_chunks)


@pytest.mark.asyncio
async def test_generate_remains_available() -> None:
    provider = FakeStreamingProvider(model="fake-model")
    request = ChatCompletionRequest(
        messages=(
            {
                "role": "user",
                "content": "Say hello.",
            },
        ),
    )

    response = await provider.generate(request)

    assert response.content == "Complete response"
    assert response.provider == "fake"
    assert response.model == "fake-model"


def test_base_provider_rejects_unimplemented_streaming() -> None:
    class NonStreamingProvider(BaseLLMProvider):
        @property
        def provider_name(self) -> str:
            return "non-streaming"

        async def generate(
            self,
            request: ChatCompletionRequest,
        ) -> ChatCompletionResponse:
            return ChatCompletionResponse(
                content="Response",
                provider=self.provider_name,
                model=self.model,
            )

    provider = NonStreamingProvider(model="test-model")
    request = ChatCompletionRequest(
        messages=(
            {
                "role": "user",
                "content": "Hello.",
            },
        ),
    )

    with pytest.raises(NotImplementedError):
        provider.stream(request)
