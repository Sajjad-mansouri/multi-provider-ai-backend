from unittest.mock import AsyncMock, Mock

import pytest

from multi_provider_ai_backend.providers.models import (
    ChatCompletionResponse,
    TokenUsage,
)
from multi_provider_ai_backend.schemas.chat import (
    ChatCompletionInput,
)
from multi_provider_ai_backend.schemas.structured_output import (
    StructuredChatCompletionOutput,
)
from multi_provider_ai_backend.services.chat import ChatService


@pytest.mark.asyncio
async def test_chat_service_preserves_usage_for_text_response() -> None:
    usage = TokenUsage(
        input_tokens=100,
        output_tokens=50,
        total_tokens=150,
    )

    provider_response = ChatCompletionResponse(
        content="Hello",
        provider="gemini",
        model="gemini-2.5-flash",
        usage=usage,
    )

    provider = Mock()
    provider.generate = AsyncMock(return_value=provider_response)
    provider.provider_name = "gemini"

    provider_factory = Mock()
    provider_factory.settings.default_provider = "gemini"
    provider_factory.create.return_value = provider

    prompt_builder = Mock()
    prompt_builder.build.side_effect = lambda messages: messages

    service = ChatService(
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

    result = await service.complete(request)

    assert result is provider_response
    assert result.usage == usage


@pytest.mark.asyncio
async def test_chat_service_preserves_usage_for_structured_response() -> None:
    usage = TokenUsage(
        input_tokens=100,
        output_tokens=50,
        total_tokens=150,
    )

    provider_response = ChatCompletionResponse(
        content='{"answer": "Hello"}',
        provider="gemini",
        model="gemini-2.5-flash",
        usage=usage,
    )

    provider = Mock()
    provider.generate = AsyncMock(return_value=provider_response)
    provider.provider_name = "gemini"

    provider_factory = Mock()
    provider_factory.settings.default_provider = "gemini"
    provider_factory.create.return_value = provider

    prompt_builder = Mock()
    prompt_builder.build.side_effect = lambda messages: messages

    json_output_parser = Mock()
    json_output_parser.parse_object.return_value = {
        "answer": "Hello",
    }

    service = ChatService(
        provider_factory=provider_factory,
        prompt_builder=prompt_builder,
        json_output_parser=json_output_parser,
    )

    request = ChatCompletionInput(
        messages=(
            {
                "role": "user",
                "content": "Return JSON",
            },
        ),
        response_format={
            "type": "json",
        },
    )

    result = await service.complete(request)

    assert isinstance(result, StructuredChatCompletionOutput)
    assert result.content == {"answer": "Hello"}
    assert result.usage == usage
