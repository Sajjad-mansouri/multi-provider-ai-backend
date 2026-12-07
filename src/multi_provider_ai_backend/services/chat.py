from time import perf_counter

from opentelemetry.trace import Status, StatusCode, Tracer

from multi_provider_ai_backend.core.exceptions import CircuitBreakerOpenException
from multi_provider_ai_backend.observability.metrics import MetricsCollector
from multi_provider_ai_backend.prompts.builder import PromptBuilder
from multi_provider_ai_backend.providers.factory import ProviderFactory
from multi_provider_ai_backend.providers.models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
)
from multi_provider_ai_backend.resilience.circuit_breaker_registry import (
    CircuitBreakerRegistry,
)
from multi_provider_ai_backend.resilience.fallback import (
    ProviderFallbackExecutor,
)
from multi_provider_ai_backend.resilience.retry import RetryExecutor
from multi_provider_ai_backend.schemas.chat import (
    ChatCompletionInput,
    ChatCompletionOutput,
)
from multi_provider_ai_backend.schemas.structured_output import (
    StructuredChatCompletionOutput,
)
from multi_provider_ai_backend.services.cost import CostCalculator
from multi_provider_ai_backend.services.structured_output import JSONOutputParser


class ChatService:
    def __init__(
        self,
        provider_factory: ProviderFactory,
        prompt_builder: PromptBuilder,
        retry_executor: RetryExecutor | None = None,
        circuit_breaker_registry: CircuitBreakerRegistry | None = None,
        fallback_executor: ProviderFallbackExecutor | None = None,
        json_output_parser: JSONOutputParser | None = None,
        cost_calculator: CostCalculator | None = None,
        tracer: Tracer | None = None,
        metrics: MetricsCollector | None = None,
    ) -> None:
        self.provider_factory = provider_factory
        self.prompt_builder = prompt_builder
        self.retry_executor = retry_executor or RetryExecutor()
        self.circuit_breaker_registry = circuit_breaker_registry
        self.fallback_executor = fallback_executor or ProviderFallbackExecutor(enabled=False)
        self.json_output_parser = json_output_parser or JSONOutputParser()
        self.cost_calculator = cost_calculator
        self.tracer = tracer
        self.metrics = metrics

    async def complete(
        self,
        request: ChatCompletionInput,
    ) -> ChatCompletionOutput | StructuredChatCompletionOutput:
        if self.tracer is None:
            return await self._complete(request)

        with self.tracer.start_as_current_span(
            "chat.complete",
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            start_time = perf_counter()

            span.set_attribute(
                "app.llm.requested_provider",
                request.provider or self.provider_factory.settings.default_provider,
            )
            span.set_attribute(
                "app.llm.response_format",
                request.response_format.type,
            )
            span.set_attribute(
                "app.llm.message_count",
                len(request.messages),
            )

            try:
                result = await self._complete(request)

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
                span.set_attribute("app.llm.provider", result.provider)
                span.set_attribute("app.llm.model", result.model)
                return result

            finally:
                duration_ms = (perf_counter() - start_time) * 1000
                span.set_attribute("app.llm.duration_ms", duration_ms)

    async def _complete(
        self,
        request: ChatCompletionInput,
    ) -> ChatCompletionOutput | StructuredChatCompletionOutput:
        primary_provider_name = request.provider or self.provider_factory.settings.default_provider

        fallback_provider_name = None

        if request.provider is None and self.fallback_executor.enabled:
            fallback_provider_name = self._get_fallback_provider_name(primary_provider_name)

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

        async def execute_provider(
            provider_name: str,
        ) -> ChatCompletionResponse:
            provider = self.provider_factory.create(provider_name)

            async def generate() -> ChatCompletionResponse:
                return await provider.generate(provider_request)

            async def retry_operation() -> ChatCompletionResponse:
                return await self.retry_executor.execute(generate)

            if self.circuit_breaker_registry is None:
                return await retry_operation()

            circuit_breaker = self.circuit_breaker_registry.get(provider.provider_name)

            try:
                return await circuit_breaker.execute(retry_operation)

            except CircuitBreakerOpenException as exc:
                if self.metrics is not None:
                    self.metrics.observe_llm_error(
                        provider=provider.provider_name,
                        model=provider.model,
                        error=exc,
                    )
                raise

        provider_response = await self.fallback_executor.execute(
            primary_provider=primary_provider_name,
            fallback_provider=fallback_provider_name,
            operation=execute_provider,
        )

        estimated_cost = None

        if self.cost_calculator is not None and provider_response.usage is not None:
            estimated_cost = self.cost_calculator.calculate(
                provider=provider_response.provider,
                model=provider_response.model,
                usage=provider_response.usage,
            )

        if request.response_format.type == "text":
            return ChatCompletionOutput(
                content=provider_response.content,
                provider=provider_response.provider,
                model=provider_response.model,
                usage=provider_response.usage,
                estimated_cost=estimated_cost,
            )

        try:
            parsed_content = self.json_output_parser.parse_object(
                provider_response.content,
            )
        except Exception as exc:
            if self.metrics is not None:
                self.metrics.observe_llm_error(
                    provider=provider_response.provider,
                    model=provider_response.model,
                    error=exc,
                )
            raise

        return StructuredChatCompletionOutput(
            content=parsed_content,
            provider=provider_response.provider,
            model=provider_response.model,
            usage=provider_response.usage,
            estimated_cost=estimated_cost,
        )

    @staticmethod
    def _get_fallback_provider_name(
        primary_provider: str,
    ) -> str:
        fallback_providers = {
            "gemini": "coarena",
            "coarena": "gemini",
        }

        try:
            return fallback_providers[primary_provider]

        except KeyError as exc:
            raise ValueError(f"No fallback provider configured for '{primary_provider}'.") from exc
