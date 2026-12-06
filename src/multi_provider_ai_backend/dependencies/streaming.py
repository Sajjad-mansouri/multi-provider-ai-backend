from typing import Annotated

from fastapi import Depends

from multi_provider_ai_backend.dependencies.cost import CostCalculatorDep
from multi_provider_ai_backend.dependencies.providers import ProviderFactoryDep
from multi_provider_ai_backend.prompts.builder import PromptBuilder
from multi_provider_ai_backend.services.streaming import StreamingService


def get_streaming_service(
    provider_factory: ProviderFactoryDep,
    cost_calculator: CostCalculatorDep,
) -> StreamingService:
    return StreamingService(
        provider_factory=provider_factory,
        prompt_builder=PromptBuilder(),
        cost_calculator=cost_calculator,
    )


StreamingServiceDep = Annotated[
    StreamingService,
    Depends(get_streaming_service),
]
