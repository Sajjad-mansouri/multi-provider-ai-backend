from multi_provider_ai_backend.providers.factory import ProviderFactory
from multi_provider_ai_backend.providers.models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
)
from multi_provider_ai_backend.schemas.chat import ChatCompletionInput


class ChatService:
    def __init__(self, provider_factory: ProviderFactory) -> None:
        self.provider_factory = provider_factory

    async def complete(self, request: ChatCompletionInput) -> ChatCompletionResponse:
        provider = self.provider_factory.create(request.provider)

        provider_request = ChatCompletionRequest(
            messages=tuple(
                ChatMessage(role=message.role, content=message.content)
                for message in request.messages
            ),
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        )

        return await provider.generate(provider_request)
