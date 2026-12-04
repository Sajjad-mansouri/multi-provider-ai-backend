from collections.abc import Callable

from multi_provider_ai_backend.providers.base import BaseLLMProvider

ProviderBuilder = Callable[[], BaseLLMProvider]


class ProviderRegistry:
    def __init__(self) -> None:
        self._builders: dict[str, ProviderBuilder] = {}

    def register(self, provider_name: str, builder: ProviderBuilder) -> None:
        normalized_name = provider_name.strip().lower()

        if not normalized_name:
            raise ValueError("Provider name cannot be empty.")

        if normalized_name in self._builders:
            raise ValueError(f"Provider '{normalized_name}' is already registered.")

        self._builders[normalized_name] = builder

    def get_builder(self, provider_name: str) -> ProviderBuilder:
        normalized_name = provider_name.strip().lower()

        try:
            return self._builders[normalized_name]

        except KeyError as exc:
            raise ValueError(f"Provider '{normalized_name}' is not registered.") from exc

    def is_registered(self, provider_name: str) -> bool:
        normalized_name = provider_name.strip().lower()
        return normalized_name in self._builders

    def list_providers(self) -> tuple[str, ...]:
        return tuple(self._builders)
