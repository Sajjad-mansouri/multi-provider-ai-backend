from typing import Annotated

from fastapi import Depends

from multi_provider_ai_backend.dependencies.container import ContainerDep
from multi_provider_ai_backend.services.cost import CostCalculator


def get_cost_calculator(
    container: ContainerDep,
) -> CostCalculator:
    return container.cost_calculator


CostCalculatorDep = Annotated[
    CostCalculator,
    Depends(get_cost_calculator),
]
