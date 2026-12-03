from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="APP_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = Field(default="Multi-Provider AI Backend", min_length=1)
    app_version: str = Field(default="0.1.0", min_length=1)
    environment: Literal[
        "development",
        "testing",
        "production",
    ] = "development"

    debug: bool = False
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITITCAL"] = "INFO"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
