from collections.abc import AsyncIterator
from contextlib import aclosing

from multi_provider_ai_backend.prompts.builder import PromptBuilder
from multi_provider_ai_backend.providers.factory import ProviderFactory
from multi_provider_ai_backend.providers.models import (
    ChatCompletionRequest,
    ChatCompletionStreamEvent,
    ChatMessage,
)
from multi_provider_ai_backend.schemas.chat import ChatCompletionInput


class StreamingService:
    def __init__(
        self,
        provider_factory: ProviderFactory,
        prompt_builder: PromptBuilder,
    ) -> None:
        self.provider_factory = provider_factory
        self.prompt_builder = prompt_builder

    async def stream(
        self,
        request: ChatCompletionInput,
    ) -> AsyncIterator[ChatCompletionStreamEvent]:
        provider_name = request.provider or self.provider_factory.settings.default_provider

        messages = tuple(
            ChatMessage(
                role=message.role,
                content=message.content,
            )
            for message in request.messages
        )

        prepared_messages = self.prompt_builder.build(
            messages=messages,
        )

        provider_request = ChatCompletionRequest(
            messages=prepared_messages,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            response_format=request.response_format.type,
        )

        provider = self.provider_factory.create(provider_name)

        async with aclosing(provider.stream(provider_request)) as provider_stream:
            async for event in provider_stream:
                yield event
