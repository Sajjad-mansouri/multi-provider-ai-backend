from dataclasses import dataclass

from multi_provider_ai_backend.core.config import Settings
from multi_provider_ai_backend.providers.factory import ProviderFactory


@dataclass(slots=True)
class ApplicationContainer:
    settings: Settings
    provider_factory: ProviderFactory
