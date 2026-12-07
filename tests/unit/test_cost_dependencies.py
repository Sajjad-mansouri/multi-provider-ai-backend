from unittest.mock import Mock

from multi_provider_ai_backend.dependencies.cost import get_cost_calculator
from multi_provider_ai_backend.services.cost import CostCalculator


def test_get_cost_calculator_returns_container_instance() -> None:
    cost_calculator = Mock(spec=CostCalculator)

    container = Mock()
    container.cost_calculator = cost_calculator

    result = get_cost_calculator(container=container)

    assert result is cost_calculator
