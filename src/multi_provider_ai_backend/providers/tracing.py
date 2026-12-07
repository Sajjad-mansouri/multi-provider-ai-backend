from collections.abc import AsyncIterator
from contextlib import aclosing
from time import perf_counter

from opentelemetry.trace import Status, StatusCode, Tracer

from multi_provider_ai_backend.providers.base import BaseLLMProvider
from multi_provider_ai_backend.providers.models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionStreamEvent,
)


class TracingLLMProvider(BaseLLMProvider):
    def __init__(
        self,
        provider: BaseLLMProvider,
        tracer: Tracer,
    ) -> None:
        super().__init__(model=provider.model)

        self.provider = provider
        self.tracer = tracer

    @property
    def provider_name(self) -> str:
        return self.provider.provider_name

    async def generate(
        self,
        request: ChatCompletionRequest,
    ) -> ChatCompletionResponse:
        with self.tracer.start_as_current_span(
            "provider.generate",
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            start_time = perf_counter()

            span.set_attribute("app.llm.provider", self.provider_name)
            span.set_attribute("app.llm.model", self.model)
            span.set_attribute("app.llm.operation", "generate")

            try:
                response = await self.provider.generate(request)

            except Exception as exc:
                span.record_exception(exc)
                span.set_status(
                    Status(
                        status_code=StatusCode.ERROR,
                        description=str(exc),
                    )
                )
                raise

            else:
                span.set_status(Status(status_code=StatusCode.OK))
                return response

            finally:
                duration_ms = (perf_counter() - start_time) * 1000
                span.set_attribute("app.llm.duration_ms", duration_ms)

    def stream(
        self,
        request: ChatCompletionRequest,
    ) -> AsyncIterator[ChatCompletionStreamEvent]:
        return self._stream(request)

    async def _stream(
        self,
        request: ChatCompletionRequest,
    ) -> AsyncIterator[ChatCompletionStreamEvent]:
        with self.tracer.start_as_current_span(
            "provider.stream",
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            start_time = perf_counter()

            span.set_attribute("app.llm.provider", self.provider_name)
            span.set_attribute("app.llm.model", self.model)
            span.set_attribute("app.llm.operation", "stream")

            try:
                async with aclosing(self.provider.stream(request)) as provider_stream:
                    async for event in provider_stream:
                        yield event

            except Exception as exc:
                span.record_exception(exc)
                span.set_status(
                    Status(
                        status_code=StatusCode.ERROR,
                        description=str(exc),
                    )
                )
                raise

            else:
                span.set_status(Status(status_code=StatusCode.OK))

            finally:
                duration_ms = (perf_counter() - start_time) * 1000
                span.set_attribute("app.llm.duration_ms", duration_ms)
