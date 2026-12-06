import pytest
from opentelemetry.sdk.trace import TracerProvider

from multi_provider_ai_backend.core.config import Settings
from multi_provider_ai_backend.providers.base import BaseLLMProvider
from multi_provider_ai_backend.providers.factory import ProviderFactory
from multi_provider_ai_backend.providers.metrics import MetricsLLMProvider
from multi_provider_ai_backend.providers.models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
)
from multi_provider_ai_backend.providers.registry import ProviderRegistry
from multi_provider_ai_backend.providers.tracing import TracingLLMProvider


class FakeGeminiProvider(BaseLLMProvider):
    @property
    def provider_name(self) -> str:
        return "gemini"

    async def generate(
        self,
        request: ChatCompletionRequest,
    ) -> ChatCompletionResponse:
        return ChatCompletionResponse(
            content="Gemini fake response",
            provider=self.provider_name,
            model=self.model,
        )


class FakeCoarenaProvider(BaseLLMProvider):
    @property
    def provider_name(self) -> str:
        return "coarena"

    async def generate(
        self,
        request: ChatCompletionRequest,
    ) -> ChatCompletionResponse:
        return ChatCompletionResponse(
            content="Coarena fake response",
            provider=self.provider_name,
            model=self.model,
        )


def test_factory_creates_default_provider() -> None:
    settings = Settings(default_provider="gemini", _env_file=None)
    registry = ProviderRegistry()
    registry.register("gemini", lambda: FakeGeminiProvider(model="fake-gemini-model"))

    factory = ProviderFactory(settings=settings, registry=registry)
    provider = factory.create()
    assert isinstance(provider, FakeGeminiProvider)
    assert provider.provider_name == "gemini"


def test_factory_create_explicit_provider() -> None:
    settings = Settings(default_provider="gemini", _env_file=None)

    registry = ProviderRegistry()

    registry.register("gemini", lambda: FakeGeminiProvider(model="fake-gemini-model"))

    registry.register("coarena", lambda: FakeCoarenaProvider(model="fake-coarena-model"))

    factory = ProviderFactory(settings=settings, registry=registry)

    provider = factory.create("coarena")

    assert isinstance(provider, FakeCoarenaProvider)
    assert provider.provider_name == "coarena"


def test_factory_raises_error_for_unregistered_provider() -> None:
    settings = Settings(
        default_provider="gemini",
        _env_file=None,
    )

    registry = ProviderRegistry()
    factory = ProviderFactory(
        settings=settings,
        registry=registry,
    )

    with pytest.raises(ValueError, match="is not registered"):
        factory.create()


def test_factory_wraps_provider_when_metrics_are_configured() -> None:
    from multi_provider_ai_backend.observability.metrics import MetricsCollector
    from multi_provider_ai_backend.providers.metrics import MetricsLLMProvider

    settings = Settings(
        default_provider="gemini",
        _env_file=None,
    )

    registry = ProviderRegistry()
    registry.register(
        "gemini",
        lambda: FakeGeminiProvider(model="fake-gemini-model"),
    )

    metrics = MetricsCollector()

    factory = ProviderFactory(
        settings=settings,
        registry=registry,
        metrics=metrics,
    )

    provider = factory.create()

    assert isinstance(provider, MetricsLLMProvider)
    assert provider.provider_name == "gemini"
    assert provider.model == "fake-gemini-model"


def test_factory_wraps_provider_with_tracing_and_metrics() -> None:
    from multi_provider_ai_backend.observability.metrics import MetricsCollector

    settings = Settings(
        default_provider="gemini",
        _env_file=None,
    )

    registry = ProviderRegistry()
    registry.register(
        "gemini",
        lambda: FakeGeminiProvider(model="fake-gemini-model"),
    )

    metrics = MetricsCollector()
    tracer_provider = TracerProvider()
    tracer = tracer_provider.get_tracer(
        "tests.providers.factory",
    )

    factory = ProviderFactory(
        settings=settings,
        registry=registry,
        metrics=metrics,
        tracer=tracer,
    )

    try:
        provider = factory.create()

        assert isinstance(provider, TracingLLMProvider)
        assert provider.provider_name == "gemini"
        assert provider.model == "fake-gemini-model"

        assert isinstance(provider.provider, MetricsLLMProvider)
        assert isinstance(
            provider.provider.provider,
            FakeGeminiProvider,
        )
    finally:
        tracer_provider.shutdown()
