from typing import Annotated

from fastapi import Depends

from multi_provider_ai_backend.dependencies.providers import ProviderFactoryDep
from multi_provider_ai_backend.prompts.builder import PromptBuilder
from multi_provider_ai_backend.services.streaming import StreamingService


def get_streaming_service(
    provider_factory: ProviderFactoryDep,
) -> StreamingService:
    return StreamingService(
        provider_factory=provider_factory,
        prompt_builder=PromptBuilder(),
    )


StreamingServiceDep = Annotated[
    StreamingService,
    Depends(get_streaming_service),
]
