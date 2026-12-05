import pytest

from multi_provider_ai_backend.core.config import Settings
from multi_provider_ai_backend.core.exceptions import ProviderAPIException
from multi_provider_ai_backend.prompts.builder import PromptBuilder
from multi_provider_ai_backend.providers.factory import ProviderFactory
from multi_provider_ai_backend.providers.models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
)
from multi_provider_ai_backend.providers.registry import ProviderRegistry
from multi_provider_ai_backend.resilience.circuit_breaker import (
    CircuitBreakerPolicy,
)
from multi_provider_ai_backend.resilience.circuit_breaker_registry import (
    CircuitBreakerRegistry,
)
from multi_provider_ai_backend.resilience.fallback import (
    ProviderFallbackExecutor,
)
from multi_provider_ai_backend.resilience.retry import (
    RetryExecutor,
    RetryPolicy,
)
from multi_provider_ai_backend.schemas.chat import ChatCompletionInput
from multi_provider_ai_backend.services.chat import ChatService


class FakeProvider:
    def __init__(
        self,
        provider_name: str,
        outcomes: list[ChatCompletionResponse | Exception] | None = None,
    ) -> None:
        self.provider_name = provider_name
        self.model = f"fake-{provider_name}-model"
        self.outcomes = list(outcomes or [])
        self.attempts = 0

    async def generate(
        self,
        request: ChatCompletionRequest,
    ) -> ChatCompletionResponse:
        self.attempts += 1

        if self.outcomes:
            outcome = self.outcomes.pop(0)

            if isinstance(outcome, Exception):
                raise outcome

            return outcome

        return ChatCompletionResponse(
            content=f"Response from {self.provider_name}",
            provider=self.provider_name,
            model=self.model,
        )


async def no_sleep(delay: float) -> None:
    pass


def create_chat_service(
    primary_provider: FakeProvider,
    fallback_provider: FakeProvider,
    retry_max_attempts: int = 2,
    circuit_failure_threshold: int = 5,
) -> ChatService:
    settings = Settings(
        default_provider="gemini",
        provider_fallback_enabled=True,
        _env_file=None,
    )

    provider_registry = ProviderRegistry()
    provider_registry.register("gemini", lambda: primary_provider)
    provider_registry.register("coarena", lambda: fallback_provider)

    provider_factory = ProviderFactory(
        settings=settings,
        registry=provider_registry,
    )

    circuit_breaker_registry = CircuitBreakerRegistry(
        providers=("gemini", "coarena"),
        policy=CircuitBreakerPolicy(
            failure_threshold=circuit_failure_threshold,
            recovery_timeout=30.0,
        ),
    )

    retry_executor = RetryExecutor(
        policy=RetryPolicy(
            max_attempts=retry_max_attempts,
            base_delay=0,
            max_delay=0,
        ),
        sleep=no_sleep,
    )

    return ChatService(
        provider_factory=provider_factory,
        prompt_builder=PromptBuilder(),
        retry_executor=retry_executor,
        circuit_breaker_registry=circuit_breaker_registry,
        fallback_executor=ProviderFallbackExecutor(
            enabled=settings.provider_fallback_enabled,
        ),
    )


def create_chat_request(
    provider: str | None = None,
) -> ChatCompletionInput:
    return ChatCompletionInput(
        provider=provider,
        messages=(
            {
                "role": "user",
                "content": "Hello",
            },
        ),
    )


@pytest.mark.asyncio
async def test_retry_exhaustion_triggers_provider_fallback() -> None:
    primary_provider = FakeProvider(
        provider_name="gemini",
        outcomes=[
            ProviderAPIException(
                provider="gemini",
                retryable=True,
            ),
            ProviderAPIException(
                provider="gemini",
                retryable=True,
            ),
        ],
    )

    fallback_provider = FakeProvider(provider_name="coarena")

    service = create_chat_service(
        primary_provider=primary_provider,
        fallback_provider=fallback_provider,
        retry_max_attempts=2,
    )

    result = await service.complete(create_chat_request())

    assert result.provider == "coarena"
    assert result.content == "Response from coarena"
    assert primary_provider.attempts == 2
    assert fallback_provider.attempts == 1


@pytest.mark.asyncio
async def test_explicit_provider_selection_disables_fallback() -> None:
    primary_provider = FakeProvider(
        provider_name="gemini",
        outcomes=[
            ProviderAPIException(
                provider="gemini",
                retryable=True,
            ),
            ProviderAPIException(
                provider="gemini",
                retryable=True,
            ),
        ],
    )

    fallback_provider = FakeProvider(provider_name="coarena")

    service = create_chat_service(
        primary_provider=primary_provider,
        fallback_provider=fallback_provider,
        retry_max_attempts=2,
    )

    with pytest.raises(ProviderAPIException):
        await service.complete(create_chat_request(provider="gemini"))

    assert primary_provider.attempts == 2
    assert fallback_provider.attempts == 0


@pytest.mark.asyncio
async def test_open_circuit_breaker_triggers_fallback_without_retrying_primary() -> None:
    primary_provider = FakeProvider(
        provider_name="gemini",
        outcomes=[
            ProviderAPIException(
                provider="gemini",
                retryable=True,
            ),
        ],
    )

    fallback_provider = FakeProvider(provider_name="coarena")

    service = create_chat_service(
        primary_provider=primary_provider,
        fallback_provider=fallback_provider,
        retry_max_attempts=1,
        circuit_failure_threshold=1,
    )

    first_result = await service.complete(create_chat_request())

    assert first_result.provider == "coarena"
    assert primary_provider.attempts == 1
    assert fallback_provider.attempts == 1

    second_result = await service.complete(create_chat_request())

    assert second_result.provider == "coarena"
    assert primary_provider.attempts == 1
    assert fallback_provider.attempts == 2
