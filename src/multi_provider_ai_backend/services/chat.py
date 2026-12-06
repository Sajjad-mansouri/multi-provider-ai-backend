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
from multi_provider_ai_backend.schemas.chat import ChatCompletionInput
from multi_provider_ai_backend.schemas.structured_output import (
    StructuredChatCompletionOutput,
)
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
    ) -> None:
        self.provider_factory = provider_factory
        self.prompt_builder = prompt_builder
        self.retry_executor = retry_executor or RetryExecutor()
        self.circuit_breaker_registry = circuit_breaker_registry
        self.fallback_executor = fallback_executor or ProviderFallbackExecutor(enabled=False)
        self.json_output_parser = json_output_parser or JSONOutputParser()

    async def complete(
        self,
        request: ChatCompletionInput,
    ) -> ChatCompletionResponse | StructuredChatCompletionOutput:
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

            return await circuit_breaker.execute(retry_operation)

        provider_response = await self.fallback_executor.execute(
            primary_provider=primary_provider_name,
            fallback_provider=fallback_provider_name,
            operation=execute_provider,
        )

        if request.response_format.type == "text":
            return provider_response

        parsed_content = self.json_output_parser.parse_object(
            provider_response.content,
        )

        return StructuredChatCompletionOutput(
            content=parsed_content,
            provider=provider_response.provider,
            model=provider_response.model,
            usage=provider_response.usage,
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
