from abc import ABC, abstractmethod

from multi_provider_ai_backend.providers.models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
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
