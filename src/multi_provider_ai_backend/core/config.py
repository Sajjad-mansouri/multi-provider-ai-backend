from decimal import Decimal
from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, model_validator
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
    log_level: Literal[
        "DEBUG",
        "INFO",
        "WARNING",
        "ERROR",
        "CRITICAL",
    ] = "INFO"

    default_provider: Literal["gemini", "coarena"] = "gemini"
    provider_fallback_enabled: bool = True

    gemini_api_key: SecretStr | None = None
    gemini_model: str = Field(default="gemini-2.5-flash", min_length=1)

    coarena_api_key: SecretStr | None = None
    coarena_model: str = Field(default="gpt-4.1-mini", min_length=1)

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
    trusted_hosts: list[str] = Field(
        default_factory=lambda: ["localhost", "127.0.0.1", "testserver"],
        min_length=1,
    )

    cors_origins: list[str] = Field(
        default_factory=list,
    )

    database_health_check_timeout: float = Field(
        default=3.0,
        gt=0,
        allow_inf_nan=False,
    )

    @model_validator(mode="after")
    def validate_production_settings(self) -> "Settings":
        if self.environment != "production":
            return self

        if self.debug:
            raise ValueError("Debug mode must be disabled in production.")

        if self.log_level == "DEBUG":
            raise ValueError("DEBUG log level is not allowed in production.")

        if self.database_echo:
            raise ValueError("Database SQL echo must be disabled in production.")

        if not self.trusted_hosts:
            raise ValueError("At least one trusted host must be configured in production.")

        if "*" in self.trusted_hosts:
            raise ValueError("Wildcard trusted hosts are not allowed in production.")

        if not self.cors_origins:
            raise ValueError("At least one CORS origin must be configured in production.")

        if "*" in self.cors_origins:
            raise ValueError("Wildcard CORS origins are not allowed in production.")

        provider_api_keys = {
            "gemini": self.gemini_api_key,
            "coarena": self.coarena_api_key,
        }

        if provider_api_keys[self.default_provider] is None:
            raise ValueError(
                f"An API key for the default provider "
                f"'{self.default_provider}' is required in production."
            )

        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
