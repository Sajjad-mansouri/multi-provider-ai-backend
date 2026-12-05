from types import SimpleNamespace

import pytest

from multi_provider_ai_backend.core.exceptions import (
    StructuredOutputParsingException,
)
from multi_provider_ai_backend.prompts.builder import PromptBuilder
from multi_provider_ai_backend.providers.models import (
    ChatCompletionResponse,
)
from multi_provider_ai_backend.resilience.fallback import ProviderFallbackExecutor
from multi_provider_ai_backend.schemas.chat import ChatCompletionInput
from multi_provider_ai_backend.services.chat import ChatService


class FakeProvider:
    provider_name = "coarena"

    def __init__(self, content: str) -> None:
        self.content = content
        self.last_request = None

    async def generate(self, request):
        self.last_request = request

        return ChatCompletionResponse(
            content=self.content,
            provider=self.provider_name,
            model="gpt-6-luna",
        )


class FakeProviderFactory:
    def __init__(self, provider: FakeProvider) -> None:
        self.provider = provider
        self.settings = SimpleNamespace(
            default_provider="coarena",
        )

    def create(self, provider_name: str) -> FakeProvider:
        assert provider_name == self.provider.provider_name
        return self.provider


@pytest.mark.asyncio
async def test_chat_service_returns_text_response() -> None:
    provider = FakeProvider(
        content="FastAPI is a Python web framework.",
    )

    service = ChatService(
        provider_factory=FakeProviderFactory(provider),
        prompt_builder=PromptBuilder(),
        fallback_executor=ProviderFallbackExecutor(enabled=False),
    )

    request = ChatCompletionInput(
        messages=(
            {
                "role": "user",
                "content": "Explain FastAPI.",
            },
        ),
    )

    response = await service.complete(request)

    assert response.content == "FastAPI is a Python web framework."
    assert response.provider == "coarena"
    assert response.model == "gpt-6-luna"
    assert provider.last_request.response_format == "text"


@pytest.mark.asyncio
async def test_chat_service_parses_structured_json_response() -> None:
    provider = FakeProvider(
        content='{"name": "John", "age": 28}',
    )

    service = ChatService(
        provider_factory=FakeProviderFactory(provider),
        prompt_builder=PromptBuilder(),
        fallback_executor=ProviderFallbackExecutor(enabled=False),
    )

    request = ChatCompletionInput(
        messages=(
            {
                "role": "user",
                "content": "Extract the name and age.",
            },
        ),
        response_format={
            "type": "json",
        },
    )

    response = await service.complete(request)

    assert response.content == {
        "name": "John",
        "age": 28,
    }
    assert response.provider == "coarena"
    assert response.model == "gpt-6-luna"
    assert provider.last_request.response_format == "json"


@pytest.mark.asyncio
async def test_chat_service_rejects_invalid_structured_json() -> None:
    provider = FakeProvider(
        content='{"name": "John", "age": }',
    )

    service = ChatService(
        provider_factory=FakeProviderFactory(provider),
        prompt_builder=PromptBuilder(),
        fallback_executor=ProviderFallbackExecutor(enabled=False),
    )

    request = ChatCompletionInput(
        messages=(
            {
                "role": "user",
                "content": "Extract the name and age.",
            },
        ),
        response_format={
            "type": "json",
        },
    )

    from multi_provider_ai_backend.core.exceptions import (
        StructuredOutputParsingException,
    )

    with pytest.raises(StructuredOutputParsingException):
        await service.complete(request)


@pytest.mark.asyncio
async def test_chat_service_rejects_json_array_response() -> None:
    provider = FakeProvider(
        content='[{"name": "John"}]',
    )

    service = ChatService(
        provider_factory=FakeProviderFactory(provider),
        prompt_builder=PromptBuilder(),
        fallback_executor=ProviderFallbackExecutor(enabled=False),
    )

    request = ChatCompletionInput(
        messages=(
            {
                "role": "user",
                "content": "Extract the name.",
            },
        ),
        response_format={
            "type": "json",
        },
    )

    with pytest.raises(StructuredOutputParsingException):
        await service.complete(request)
