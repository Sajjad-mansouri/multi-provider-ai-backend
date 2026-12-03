from dataclasses import dataclass

from multi_provider_ai_backend.core.config import Settings


@dataclass(slots=True)
class ApplicationContainer:
    settings: Settings
