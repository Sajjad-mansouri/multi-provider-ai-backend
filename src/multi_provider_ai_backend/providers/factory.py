from multi_provider_ai_backend.core.config import Settings
from multi_provider_ai_backend.providers.base import BaseLLMProvider
from multi_provider_ai_backend.providers.registry import ProviderRegistry


class ProviderFactory:
    def __init__(self, settings: Settings, registry: ProviderRegistry) -> None:
        self.settings = settings
        self.registry = registry

    def create(
        self,
        provider_name: str | None = None,
    ) -> BaseLLMProvider:

        selected_provider = provider_name or self.settings.default_provider

        builder = self.registry.get_builder(selected_provider)

        return builder()
