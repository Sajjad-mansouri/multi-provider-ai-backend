import pytest
from pydantic import ValidationError

from multi_provider_ai_backend.core.config import Settings


def test_settings_load_environment_variables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APP_APP_NAME", "Test Backend")
    monkeypatch.setenv("APP_ENVIRONMENT", "testing")
    monkeypatch.setenv("APP_DEBUG", "true")
    monkeypatch.setenv("APP_LOG_LEVEL", "DEBUG")

    settings = Settings(_env_file=None)

    assert settings.app_name == "Test Backend"
    assert settings.environment == "testing"
    assert settings.debug is True
    assert settings.log_level == "DEBUG"


def test_settings_use_default_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    environment_variables = [
        "APP_APP_NAME",
        "APP_APP_VERSION",
        "APP_ENVIRONMENT",
        "APP_DEBUG",
        "APP_LOG_LEVEL",
    ]

    for variable in environment_variables:
        monkeypatch.delenv(variable, raising=False)

    settings = Settings(_env_file=None)

    assert settings.app_name == "Multi-Provider AI Backend"
    assert settings.app_version == "0.1.0"
    assert settings.environment == "development"
    assert settings.debug is False
    assert settings.log_level == "INFO"


def test_settings_reject_invalid_environment() -> None:
    with pytest.raises(ValidationError):
        Settings(
            environment="invalid",
            _env_file=None,
        )


def test_settings_reject_invalid_log_level() -> None:
    with pytest.raises(ValidationError):
        Settings(
            log_level="TRACE",
            _env_file=None,
        )
