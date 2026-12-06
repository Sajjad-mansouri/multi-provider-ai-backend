from collections.abc import AsyncIterator
from contextlib import aclosing
from time import perf_counter

from multi_provider_ai_backend.observability.metrics import MetricsCollector
from multi_provider_ai_backend.providers.base import BaseLLMProvider
from multi_provider_ai_backend.providers.models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionStreamEvent,
)


class MetricsLLMProvider(BaseLLMProvider):
    def __init__(
        self,
        provider: BaseLLMProvider,
        metrics: MetricsCollector,
    ) -> None:
        super().__init__(model=provider.model)

        self.provider = provider
        self.metrics = metrics

    @property
    def provider_name(self) -> str:
        return self.provider.provider_name

    async def generate(
        self,
        request: ChatCompletionRequest,
    ) -> ChatCompletionResponse:
        start_time = perf_counter()
        status = "error"

        try:
            response = await self.provider.generate(request)
            status = "success"
            return response

        finally:
            duration = perf_counter() - start_time

            self.metrics.observe_provider_request(
                provider=self.provider_name,
                model=self.model,
                status=status,
                duration=duration,
            )

    async def stream(
        self,
        request: ChatCompletionRequest,
    ) -> AsyncIterator[ChatCompletionStreamEvent]:
        start_time = perf_counter()
        status = "error"

        try:
            async with aclosing(self.provider.stream(request)) as provider_stream:
                async for event in provider_stream:
                    yield event

            status = "success"
        finally:
            duration = perf_counter() - start_time

            self.metrics.observe_provider_request(
                provider=self.provider_name,
                model=self.model,
                status=status,
                duration=duration,
            )
