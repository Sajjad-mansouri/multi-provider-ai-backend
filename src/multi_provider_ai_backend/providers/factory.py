from opentelemetry.trace import Tracer

from multi_provider_ai_backend.core.config import Settings
from multi_provider_ai_backend.observability.metrics import MetricsCollector
from multi_provider_ai_backend.providers.base import BaseLLMProvider
from multi_provider_ai_backend.providers.metrics import MetricsLLMProvider
from multi_provider_ai_backend.providers.registry import ProviderRegistry
from multi_provider_ai_backend.providers.tracing import TracingLLMProvider


class ProviderFactory:
    def __init__(
        self,
        settings: Settings,
        registry: ProviderRegistry,
        metrics: MetricsCollector | None = None,
        tracer: Tracer | None = None,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.metrics = metrics
        self.tracer = tracer

    def create(
        self,
        provider_name: str | None = None,
    ) -> BaseLLMProvider:
        selected_provider = provider_name or self.settings.default_provider

        builder = self.registry.get_builder(selected_provider)

        provider = builder()

        if self.metrics is not None:
            provider = MetricsLLMProvider(
                provider=provider,
                metrics=self.metrics,
            )

        if self.tracer is not None:
            provider = TracingLLMProvider(
                provider=provider,
                tracer=self.tracer,
            )

        return provider
