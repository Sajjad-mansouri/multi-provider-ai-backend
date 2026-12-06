from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field

from multi_provider_ai_backend.core.config import Settings


class ModelPricing(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    input_price_per_million: Decimal = Field(
        ge=0,
        allow_inf_nan=False,
    )
    output_price_per_million: Decimal = Field(
        ge=0,
        allow_inf_nan=False,
    )
    cached_input_price_per_million: Decimal | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
    )


class PricingRegistry:
    def __init__(
        self,
        pricing: dict[tuple[str, str], ModelPricing] | None = None,
    ) -> None:
        self._pricing = dict(pricing or {})

    @classmethod
    def from_settings(cls, settings: Settings) -> "PricingRegistry":
        pricing: dict[tuple[str, str], ModelPricing] = {}

        provider_pricing = (
            (
                "gemini",
                settings.gemini_model,
                settings.gemini_input_price_per_million,
                settings.gemini_output_price_per_million,
                settings.gemini_cached_input_price_per_million,
            ),
            (
                "coarena",
                settings.coarena_model,
                settings.coarena_input_price_per_million,
                settings.coarena_output_price_per_million,
                settings.coarena_cached_input_price_per_million,
            ),
        )

        for (
            provider,
            model,
            input_price,
            output_price,
            cached_input_price,
        ) in provider_pricing:
            if input_price is None or output_price is None:
                continue

            pricing[(provider, model)] = ModelPricing(
                input_price_per_million=input_price,
                output_price_per_million=output_price,
                cached_input_price_per_million=cached_input_price,
            )

        return cls(pricing)

    def get(
        self,
        provider: str,
        model: str,
    ) -> ModelPricing | None:
        return self._pricing.get((provider, model))
