from decimal import Decimal

import pytest

from multi_provider_ai_backend.core.config import Settings
from multi_provider_ai_backend.providers.models import TokenUsage
from multi_provider_ai_backend.services.cost import CostCalculator
from multi_provider_ai_backend.services.pricing import (
    ModelPricing,
    PricingRegistry,
)


@pytest.fixture
def pricing_registry() -> PricingRegistry:
    return PricingRegistry(
        {
            ("gemini", "gemini-2.5-flash"): ModelPricing(
                input_price_per_million=Decimal("1"),
                output_price_per_million=Decimal("4"),
                cached_input_price_per_million=Decimal("0.25"),
            ),
        }
    )


@pytest.fixture
def calculator(
    pricing_registry: PricingRegistry,
) -> CostCalculator:
    return CostCalculator(pricing_registry)


def test_calculates_cost_with_cached_input(
    calculator: CostCalculator,
) -> None:
    usage = TokenUsage(
        input_tokens=10_000,
        output_tokens=3_000,
        total_tokens=13_000,
        cached_input_tokens=2_000,
    )

    result = calculator.calculate(
        provider="gemini",
        model="gemini-2.5-flash",
        usage=usage,
    )

    assert result == Decimal("0.0205")


def test_calculates_cost_without_cached_input(
    calculator: CostCalculator,
) -> None:
    usage = TokenUsage(
        input_tokens=10_000,
        output_tokens=3_000,
        total_tokens=13_000,
    )

    result = calculator.calculate(
        provider="gemini",
        model="gemini-2.5-flash",
        usage=usage,
    )

    assert result == Decimal("0.022")


def test_uses_input_price_when_cached_price_is_not_configured() -> None:
    registry = PricingRegistry(
        {
            ("gemini", "gemini-2.5-flash"): ModelPricing(
                input_price_per_million=Decimal("1"),
                output_price_per_million=Decimal("4"),
            ),
        }
    )
    calculator = CostCalculator(registry)

    usage = TokenUsage(
        input_tokens=10_000,
        output_tokens=3_000,
        total_tokens=13_000,
        cached_input_tokens=2_000,
    )

    result = calculator.calculate(
        provider="gemini",
        model="gemini-2.5-flash",
        usage=usage,
    )

    assert result == Decimal("0.022")


def test_returns_none_for_unknown_model(
    calculator: CostCalculator,
) -> None:
    usage = TokenUsage(
        input_tokens=100,
        output_tokens=50,
        total_tokens=150,
    )

    result = calculator.calculate(
        provider="coarena",
        model="unknown-model",
        usage=usage,
    )

    assert result is None


def test_returns_none_when_cached_tokens_exceed_input_tokens(
    calculator: CostCalculator,
) -> None:
    usage = TokenUsage(
        input_tokens=100,
        output_tokens=50,
        total_tokens=150,
        cached_input_tokens=200,
    )

    result = calculator.calculate(
        provider="gemini",
        model="gemini-2.5-flash",
        usage=usage,
    )

    assert result is None


def test_pricing_registry_loads_configured_models() -> None:
    settings = Settings(
        gemini_model="gemini-test",
        gemini_input_price_per_million=Decimal("1.5"),
        gemini_output_price_per_million=Decimal("5"),
        gemini_cached_input_price_per_million=Decimal("0.5"),
        coarena_model="coarena-test",
        coarena_input_price_per_million=Decimal("2"),
        coarena_output_price_per_million=Decimal("8"),
    )

    registry = PricingRegistry.from_settings(settings)

    gemini_pricing = registry.get("gemini", "gemini-test")
    coarena_pricing = registry.get("coarena", "coarena-test")

    assert gemini_pricing is not None
    assert gemini_pricing.input_price_per_million == Decimal("1.5")
    assert gemini_pricing.cached_input_price_per_million == Decimal("0.5")

    assert coarena_pricing is not None
    assert coarena_pricing.input_price_per_million == Decimal("2")


def test_registry_ignores_models_with_incomplete_pricing() -> None:
    settings = Settings(
        gemini_model="gemini-test",
        gemini_input_price_per_million=Decimal("1"),
    )

    registry = PricingRegistry.from_settings(settings)

    assert registry.get("gemini", "gemini-test") is None


def test_zero_pricing_is_valid() -> None:
    pricing = ModelPricing(
        input_price_per_million=Decimal("0"),
        output_price_per_million=Decimal("0"),
    )

    assert pricing.input_price_per_million == Decimal("0")


@pytest.mark.parametrize(
    "value",
    [
        Decimal("-1"),
        Decimal("NaN"),
        Decimal("Infinity"),
    ],
)
def test_negative_or_non_finite_pricing_is_rejected(
    value: Decimal,
) -> None:
    with pytest.raises(ValueError):
        ModelPricing(
            input_price_per_million=value,
            output_price_per_million=Decimal("1"),
        )
