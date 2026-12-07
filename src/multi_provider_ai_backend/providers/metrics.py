import asyncio
from collections.abc import AsyncIterator
from contextlib import aclosing
from time import perf_counter

from multi_provider_ai_backend.observability.metrics import (
    LLMStreamStatus,
    MetricsCollector,
)
from multi_provider_ai_backend.providers.base import BaseLLMProvider
from multi_provider_ai_backend.providers.models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionStreamChunk,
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

        except Exception as exc:
            self.metrics.observe_llm_error(
                provider=self.provider_name,
                model=self.model,
                error=exc,
            )
            raise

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
        chunks = 0
        status = LLMStreamStatus.EARLY_CLOSE

        try:
            async with aclosing(self.provider.stream(request)) as provider_stream:
                async for event in provider_stream:
                    if isinstance(event, ChatCompletionStreamChunk):
                        chunks += 1

                    yield event

            status = LLMStreamStatus.SUCCESS

        except asyncio.CancelledError:
            raise

        except GeneratorExit:
            raise

        except Exception as exc:
            status = LLMStreamStatus.ERROR

            self.metrics.observe_llm_error(
                provider=self.provider_name,
                model=self.model,
                error=exc,
            )
            raise

        finally:
            duration = perf_counter() - start_time

            self.metrics.observe_llm_stream(
                provider=self.provider_name,
                model=self.model,
                status=status,
                duration=duration,
                chunks=chunks,
            )

            self.metrics.observe_provider_request(
                provider=self.provider_name,
                model=self.model,
                status=(
                    "success"
                    if status is LLMStreamStatus.SUCCESS
                    else "error"
                    if status is LLMStreamStatus.ERROR
                    else "early_close"
                ),
                duration=duration,
            )
