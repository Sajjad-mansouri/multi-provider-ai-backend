from typing import Annotated

from fastapi import Depends

from multi_provider_ai_backend.dependencies.providers import ProviderFactoryDep
from multi_provider_ai_backend.services.cost import CostCalculator
from multi_provider_ai_backend.services.pricing import PricingRegistry


def get_cost_calculator(
    provider_factory: ProviderFactoryDep,
) -> CostCalculator:
    pricing_registry = PricingRegistry.from_settings(
        provider_factory.settings,
    )

    return CostCalculator(
        pricing_registry=pricing_registry,
    )


CostCalculatorDep = Annotated[
    CostCalculator,
    Depends(get_cost_calculator),
]
