import pytest

from multi_provider_ai_backend.core.config import Settings
from multi_provider_ai_backend.core.exceptions import CircuitBreakerOpenException
from multi_provider_ai_backend.observability.metrics import (
    LLMErrorType,
    MetricsCollector,
)
from multi_provider_ai_backend.prompts.builder import PromptBuilder
from multi_provider_ai_backend.providers.factory import ProviderFactory
from multi_provider_ai_backend.providers.models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
)
from multi_provider_ai_backend.providers.registry import ProviderRegistry
from multi_provider_ai_backend.schemas.chat import ChatCompletionInput
from multi_provider_ai_backend.services.chat import ChatService


class FakeProvider:
    def __init__(
        self,
        provider_name: str,
        model: str,
    ) -> None:
        self._provider_name = provider_name
        self.model = model

    @property
    def provider_name(self) -> str:
        return self._provider_name

    async def generate(
        self,
        request: ChatCompletionRequest,
    ) -> ChatCompletionResponse:
        return ChatCompletionResponse(
            content=f"Received {len(request.messages)} messages",
            provider=self.provider_name,
            model=self.model,
        )


class FakeOpenCircuitBreaker:
    async def execute(self, operation):
        raise CircuitBreakerOpenException(
            provider="gemini",
            retry_after_seconds=5.0,
        )


class FakeCircuitBreakerRegistry:
    def get(self, provider_name: str) -> FakeOpenCircuitBreaker:
        return FakeOpenCircuitBreaker()


@pytest.mark.asyncio
async def test_chat_service_uses_default_provider() -> None:
    settings = Settings(
        default_provider="gemini",
        _env_file=None,
    )

    registry = ProviderRegistry()
    registry.register(
        "gemini",
        lambda: FakeProvider(
            provider_name="gemini",
            model="fake-gemini-model",
        ),
    )

    factory = ProviderFactory(
        settings=settings,
        registry=registry,
    )

    service = ChatService(
        provider_factory=factory,
        prompt_builder=PromptBuilder(),
    )

    request = ChatCompletionInput(
        messages=({"role": "user", "content": "Hello"},),
    )

    result = await service.complete(request)

    assert result.content == "Received 2 messages"
    assert result.provider == "gemini"
    assert result.model == "fake-gemini-model"


@pytest.mark.asyncio
async def test_chat_service_uses_explicit_provider() -> None:
    settings = Settings(
        default_provider="gemini",
        _env_file=None,
    )

    registry = ProviderRegistry()
    registry.register(
        "gemini",
        lambda: FakeProvider(
            provider_name="gemini",
            model="fake-gemini-model",
        ),
    )
    registry.register(
        "coarena",
        lambda: FakeProvider(
            provider_name="coarena",
            model="fake-coarena-model",
        ),
    )

    factory = ProviderFactory(
        settings=settings,
        registry=registry,
    )

    service = ChatService(
        provider_factory=factory,
        prompt_builder=PromptBuilder(),
    )

    request = ChatCompletionInput(
        provider="coarena",
        messages=({"role": "user", "content": "Hello"},),
    )

    result = await service.complete(request)

    assert result.model == "fake-coarena-model"


@pytest.mark.asyncio
async def test_chat_service_forwards_request_parameters() -> None:
    captured_request: ChatCompletionRequest | None = None

    class CapturingProvider(FakeProvider):
        async def generate(
            self,
            request: ChatCompletionRequest,
        ) -> ChatCompletionResponse:
            nonlocal captured_request
            captured_request = request

            return ChatCompletionResponse(
                content="Captured",
                provider=self.provider_name,
                model=self.model,
            )

    settings = Settings(
        default_provider="gemini",
        _env_file=None,
    )

    registry = ProviderRegistry()
    registry.register(
        "gemini",
        lambda: CapturingProvider(
            provider_name="gemini",
            model="fake-gemini-model",
        ),
    )

    service = ChatService(
        provider_factory=ProviderFactory(
            settings=settings,
            registry=registry,
        ),
        prompt_builder=PromptBuilder(),
    )

    request = ChatCompletionInput(
        messages=(
            {"role": "system", "content": "Be concise"},
            {"role": "user", "content": "Hello"},
        ),
        temperature=0.4,
        max_tokens=120,
    )

    await service.complete(request)

    assert captured_request is not None
    assert len(captured_request.messages) == 2
    assert captured_request.messages[0].role == "system"
    assert captured_request.temperature == 0.4
    assert captured_request.max_tokens == 120


@pytest.mark.asyncio
async def test_chat_service_records_circuit_breaker_error() -> None:
    settings = Settings(
        default_provider="gemini",
        _env_file=None,
    )

    registry = ProviderRegistry()
    registry.register(
        "gemini",
        lambda: FakeProvider(
            provider_name="gemini",
            model="fake-gemini-model",
        ),
    )

    metrics = MetricsCollector()

    service = ChatService(
        provider_factory=ProviderFactory(
            settings=settings,
            registry=registry,
        ),
        prompt_builder=PromptBuilder(),
        circuit_breaker_registry=FakeCircuitBreakerRegistry(),
        metrics=metrics,
    )

    request = ChatCompletionInput(
        messages=({"role": "user", "content": "Hello"},),
    )

    with pytest.raises(CircuitBreakerOpenException):
        await service.complete(request)

    error_value = metrics.llm_errors_total.labels(
        provider="gemini",
        model="fake-gemini-model",
        error_type=LLMErrorType.CIRCUIT_BREAKER_OPEN.value,
    )._value.get()

    assert error_value == 1
