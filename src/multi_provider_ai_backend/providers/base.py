from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from multi_provider_ai_backend.providers.models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionStreamEvent,
)


class BaseLLMProvider(ABC):
    def __init__(self, model: str) -> None:
        self.model = model

    @property
    @abstractmethod
    def provider_name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    async def generate(
        self,
        request: ChatCompletionRequest,
    ) -> ChatCompletionResponse:
        raise NotImplementedError

    def stream(
        self,
        request: ChatCompletionRequest,
    ) -> AsyncIterator[ChatCompletionStreamEvent]:
        raise NotImplementedError(
            f"Streaming is not implemented for provider '{self.provider_name}'."
        )
