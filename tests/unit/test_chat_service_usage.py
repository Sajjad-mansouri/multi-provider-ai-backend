from decimal import Decimal
from unittest.mock import AsyncMock, Mock

import pytest

from multi_provider_ai_backend.providers.models import (
    ChatCompletionResponse,
    TokenUsage,
)
from multi_provider_ai_backend.schemas.chat import ChatCompletionInput
from multi_provider_ai_backend.schemas.structured_output import (
    StructuredChatCompletionOutput,
)
from multi_provider_ai_backend.services.chat import ChatService


def create_provider_factory(
    provider_response: ChatCompletionResponse,
) -> Mock:
    provider = Mock()
    provider.generate = AsyncMock(return_value=provider_response)
    provider.provider_name = provider_response.provider

    provider_factory = Mock()
    provider_factory.settings.default_provider = provider_response.provider
    provider_factory.create.return_value = provider

    return provider_factory


def create_request(response_format: str = "text") -> ChatCompletionInput:
    return ChatCompletionInput(
        messages=(
            {
                "role": "user",
                "content": "Hello",
            },
        ),
        response_format={
            "type": response_format,
        },
    )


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

    provider_factory = create_provider_factory(provider_response)

    prompt_builder = Mock()
    prompt_builder.build.side_effect = lambda messages: messages

    service = ChatService(
        provider_factory=provider_factory,
        prompt_builder=prompt_builder,
    )

    result = await service.complete(create_request())

    assert result.content == "Hello"
    assert result.provider == "gemini"
    assert result.model == "gemini-2.5-flash"
    assert result.usage == usage
    assert result.estimated_cost is None


@pytest.mark.asyncio
async def test_chat_service_calculates_cost_for_text_response() -> None:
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

    provider_factory = create_provider_factory(provider_response)

    prompt_builder = Mock()
    prompt_builder.build.side_effect = lambda messages: messages

    cost_calculator = Mock()
    cost_calculator.calculate.return_value = Decimal("0.0003")

    service = ChatService(
        provider_factory=provider_factory,
        prompt_builder=prompt_builder,
        cost_calculator=cost_calculator,
    )

    result = await service.complete(create_request())

    assert result.usage == usage
    assert result.estimated_cost == Decimal("0.0003")

    cost_calculator.calculate.assert_called_once_with(
        provider="gemini",
        model="gemini-2.5-flash",
        usage=usage,
    )


@pytest.mark.asyncio
async def test_chat_service_skips_cost_calculation_without_usage() -> None:
    provider_response = ChatCompletionResponse(
        content="Hello",
        provider="gemini",
        model="gemini-2.5-flash",
        usage=None,
    )

    provider_factory = create_provider_factory(provider_response)

    prompt_builder = Mock()
    prompt_builder.build.side_effect = lambda messages: messages

    cost_calculator = Mock()

    service = ChatService(
        provider_factory=provider_factory,
        prompt_builder=prompt_builder,
        cost_calculator=cost_calculator,
    )

    result = await service.complete(create_request())

    assert result.usage is None
    assert result.estimated_cost is None
    cost_calculator.calculate.assert_not_called()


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

    provider_factory = create_provider_factory(provider_response)

    prompt_builder = Mock()
    prompt_builder.build.side_effect = lambda messages: messages

    json_output_parser = Mock()
    json_output_parser.parse_object.return_value = {
        "answer": "Hello",
    }

    cost_calculator = Mock()
    cost_calculator.calculate.return_value = Decimal("0.0003")

    service = ChatService(
        provider_factory=provider_factory,
        prompt_builder=prompt_builder,
        json_output_parser=json_output_parser,
        cost_calculator=cost_calculator,
    )

    result = await service.complete(create_request("json"))

    assert isinstance(result, StructuredChatCompletionOutput)
    assert result.content == {"answer": "Hello"}
    assert result.usage == usage
    assert result.estimated_cost == Decimal("0.0003")

    cost_calculator.calculate.assert_called_once_with(
        provider="gemini",
        model="gemini-2.5-flash",
        usage=usage,
    )


@pytest.mark.asyncio
async def test_chat_service_allows_missing_pricing() -> None:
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

    provider_factory = create_provider_factory(provider_response)

    prompt_builder = Mock()
    prompt_builder.build.side_effect = lambda messages: messages

    cost_calculator = Mock()
    cost_calculator.calculate.return_value = None

    service = ChatService(
        provider_factory=provider_factory,
        prompt_builder=prompt_builder,
        cost_calculator=cost_calculator,
    )

    result = await service.complete(create_request())

    assert result.content == "Hello"
    assert result.usage == usage
    assert result.estimated_cost is None
