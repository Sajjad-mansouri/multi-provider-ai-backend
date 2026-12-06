from collections.abc import AsyncIterator
from contextlib import aclosing

from multi_provider_ai_backend.prompts.builder import PromptBuilder
from multi_provider_ai_backend.providers.factory import ProviderFactory
from multi_provider_ai_backend.providers.models import (
    ChatCompletionRequest,
    ChatCompletionStreamChunk,
    ChatCompletionStreamUsage,
    ChatMessage,
)
from multi_provider_ai_backend.schemas.chat import (
    ChatCompletionInput,
    ChatCompletionStreamUsageOutput,
)
from multi_provider_ai_backend.services.cost import CostCalculator


class StreamingService:
    def __init__(
        self,
        provider_factory: ProviderFactory,
        prompt_builder: PromptBuilder,
        cost_calculator: CostCalculator | None = None,
    ) -> None:
        self.provider_factory = provider_factory
        self.prompt_builder = prompt_builder
        self.cost_calculator = cost_calculator

    async def stream(
        self,
        request: ChatCompletionInput,
    ) -> AsyncIterator[ChatCompletionStreamChunk | ChatCompletionStreamUsageOutput]:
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
                if isinstance(event, ChatCompletionStreamUsage):
                    estimated_cost = None

                    if self.cost_calculator is not None:
                        estimated_cost = self.cost_calculator.calculate(
                            provider=event.provider,
                            model=event.model,
                            usage=event.usage,
                        )

                    yield ChatCompletionStreamUsageOutput(
                        provider=event.provider,
                        model=event.model,
                        usage=event.usage,
                        estimated_cost=estimated_cost,
                    )
                else:
                    yield event
