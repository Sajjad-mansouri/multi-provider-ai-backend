from decimal import Decimal

from multi_provider_ai_backend.providers.models import TokenUsage
from multi_provider_ai_backend.services.pricing import PricingRegistry


class CostCalculator:
    TOKENS_PER_MILLION = Decimal("1000000")

    def __init__(self, pricing_registry: PricingRegistry) -> None:
        self.pricing_registry = pricing_registry

    def calculate(
        self,
        provider: str,
        model: str,
        usage: TokenUsage,
    ) -> Decimal | None:
        pricing = self.pricing_registry.get(
            provider=provider,
            model=model,
        )

        if pricing is None:
            return None

        cached_input_tokens = usage.cached_input_tokens or 0

        if cached_input_tokens > usage.input_tokens:
            return None

        uncached_input_tokens = usage.input_tokens - cached_input_tokens

        input_cost = Decimal(uncached_input_tokens) * pricing.input_price_per_million

        if cached_input_tokens > 0 and pricing.cached_input_price_per_million is not None:
            cached_input_cost = (
                Decimal(cached_input_tokens) * pricing.cached_input_price_per_million
            )
        else:
            cached_input_cost = Decimal(cached_input_tokens) * pricing.input_price_per_million

        output_cost = Decimal(usage.output_tokens) * pricing.output_price_per_million

        total_cost = input_cost + cached_input_cost + output_cost

        return total_cost / self.TOKENS_PER_MILLION
