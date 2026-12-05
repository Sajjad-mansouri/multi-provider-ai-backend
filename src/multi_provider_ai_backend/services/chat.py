from multi_provider_ai_backend.prompts.builder import PromptBuilder
from multi_provider_ai_backend.providers.factory import ProviderFactory
from multi_provider_ai_backend.providers.models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
)
from multi_provider_ai_backend.resilience.retry import RetryExecutor
from multi_provider_ai_backend.schemas.chat import ChatCompletionInput


class ChatService:
    def __init__(
        self,
        provider_factory: ProviderFactory,
        prompt_builder: PromptBuilder,
        retry_excutor: RetryExecutor | None = None,
    ) -> None:
        self.provider_factory = provider_factory
        self.prompt_builder = prompt_builder
        self.retry_excutor = retry_excutor or RetryExecutor()

    async def complete(self, request: ChatCompletionInput) -> ChatCompletionResponse:
        provider = self.provider_factory.create(request.provider)

        messages = tuple(
            ChatMessage(role=message.role, content=message.content) for message in request.messages
        )
        prepared_messages = self.prompt_builder.build(messages=messages)
        provider_request = ChatCompletionRequest(
            messages=prepared_messages,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        )

        return await self.retry_excutor.execute(lambda: provider.generate(provider_request))
