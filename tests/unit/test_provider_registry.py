import pytest

from multi_provider_ai_backend.providers.base import BaseLLMProvider
from multi_provider_ai_backend.providers.models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
)
from multi_provider_ai_backend.providers.registry import ProviderRegistry


class FakeProvider(BaseLLMProvider):
    @property
    def provider_name(self) -> str:
        return "fake"

    async def generate(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        return ChatCompletionResponse(
            content="Fake response", provider=self.provider_name, model=self.model
        )


def create_fake_provider() -> BaseLLMProvider:
    return FakeProvider(model="fake-model")


def test_register_and_get_provider_builder() -> None:
    registry = ProviderRegistry()
    registry.register("fake", create_fake_provider)

    builder = registry.get_builder("fake")
    provider = builder()

    assert isinstance(provider, FakeProvider)
    assert provider.model == "fake-model"


def test_provider_names_are_normalized() -> None:
    registry = ProviderRegistry()

    registry.register("  FAKE  ", create_fake_provider)

    assert registry.is_registered("fake")
    assert registry.is_registered("FAKE")
    assert registry.list_providers() == ("fake",)


def test_register_duplicate_provider_raises_error() -> None:
    registry = ProviderRegistry()
    registry.register("fake", create_fake_provider)

    with pytest.raises(ValueError, match="already registered"):
        registry.register("fake", create_fake_provider)


def test_register_empty_provider_name_raises_error() -> None:
    registry = ProviderRegistry()

    with pytest.raises(ValueError, match="cannot be empty"):
        registry.register("  ", create_fake_provider)


def test_get_unregistered_provider_raises_error() -> None:
    registry = ProviderRegistry()

    with pytest.raises(ValueError, match="is not registered"):
        registry.get_builder("unknown")


def test_list_providers_returns_registered_names() -> None:
    registry = ProviderRegistry()

    registry.register("fake", create_fake_provider)
    registry.register("another", create_fake_provider)

    assert registry.list_providers() == ("fake", "another")
