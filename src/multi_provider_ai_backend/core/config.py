from decimal import Decimal
from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="APP_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        env_ignore_empty=True,
    )

    app_name: str = Field(default="Multi-Provider AI Backend", min_length=1)
    app_version: str = Field(default="0.1.0", min_length=1)
    tracing_service_name: str = Field(
        default="multi-provider-ai-backend",
        min_length=1,
    )
    environment: Literal[
        "development",
        "testing",
        "production",
    ] = "development"

    debug: bool = False
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITITCAL"] = "INFO"

    default_provider: Literal["gemini", "coarena"] = "gemini"
    provider_fallback_enabled: bool = True

    gemini_api_key: SecretStr | None = None
    gemini_model: str = Field(default="gemini-2.5-flash", min_length=1)

    coarena_api_key: SecretStr | None = None
    coarena_model: str = "gpt-6-luna"

    gemini_input_price_per_million: Decimal | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
    )
    gemini_output_price_per_million: Decimal | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
    )
    gemini_cached_input_price_per_million: Decimal | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
    )

    coarena_input_price_per_million: Decimal | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
    )
    coarena_output_price_per_million: Decimal | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
    )
    coarena_cached_input_price_per_million: Decimal | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
    )

    provider_connect_timeout: float = Field(
        default=5.0,
        gt=0,
        allow_inf_nan=False,
    )
    provider_read_timeout: float = Field(
        default=30.0,
        gt=0,
        allow_inf_nan=False,
    )
    provider_write_timeout: float = Field(
        default=10.0,
        gt=0,
        allow_inf_nan=False,
    )
    provider_pool_timeout: float = Field(
        default=5.0,
        gt=0,
        allow_inf_nan=False,
    )

    circuit_breaker_failure_threshold: int = Field(
        default=5,
        ge=1,
    )
    circuit_breaker_recovery_timeout: float = Field(
        default=30.0,
        gt=0,
        allow_inf_nan=False,
    )

    database_url: SecretStr = Field(
        default=SecretStr(
            "postgresql+asyncpg://postgres:postgres@localhost:5432/multi_provider_ai_backend"
        ),
    )
    database_echo: bool = False


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
