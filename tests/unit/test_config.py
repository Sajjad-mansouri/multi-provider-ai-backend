import pytest
from pydantic import SecretStr, ValidationError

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
        "APP_DEFAULT_PROVIDER",
        "APP_GEMINI_API_KEY",
        "APP_GEMINI_MODEL",
        "APP_COARENA_API_KEY",
        "APP_COARENA_MODEL",
    ]

    for variable in environment_variables:
        monkeypatch.delenv(variable, raising=False)

    settings = Settings(_env_file=None)

    assert settings.app_name == "Multi-Provider AI Backend"
    assert settings.app_version == "0.1.0"
    assert settings.environment == "development"
    assert settings.debug is False
    assert settings.log_level == "INFO"

    assert settings.default_provider == "gemini"
    assert settings.coarena_api_key is None
    assert settings.coarena_api_key is None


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


def test_settings_load_provider_configurations() -> None:

    settings = Settings(
        default_provider="coarena",
        gemini_api_key="gemini-test-key",
        coarena_api_key="coarena-test-key",
        _env_file=None,
    )

    assert settings.default_provider == "coarena"
    assert settings.gemini_api_key == SecretStr("gemini-test-key")
    assert settings.coarena_api_key == SecretStr("coarena-test-key")


def test_settings_reject_invalid_provider() -> None:
    with pytest.raises(ValidationError):
        Settings(default_provider="invalid", _env_file=None)


def test_provider_api_keys_are_secret_strings() -> None:
    settings = Settings(
        gemini_api_key="gemini-test-key",
        _env_file=None,
    )

    assert isinstance(settings.gemini_api_key, SecretStr)
    assert "gemini-test-key" not in repr(settings.gemini_api_key)


@pytest.mark.parametrize(
    ("overrides", "expected_error"),
    [
        (
            {"debug": True},
            "Debug mode must be disabled in production.",
        ),
        (
            {"log_level": "DEBUG"},
            "DEBUG log level is not allowed in production.",
        ),
        (
            {"default_provider": "gemini"},
            "An API key for the default provider 'gemini' is required",
        ),
        (
            {"default_provider": "coarena"},
            "An API key for the default provider 'coarena' is required",
        ),
        (
            {"database_echo": True},
            "Database SQL echo must be disabled in production.",
        ),
    ],
)
def test_production_settings_reject_unsafe_configuration(
    overrides: dict[str, object],
    expected_error: str,
) -> None:
    base_settings: dict[str, object] = {
        "environment": "production",
        "gemini_api_key": "test-api-key",
        "trusted_hosts": ["api.example.com"],
        "cors_origins": ["https://app.example.com"],
    }

    if expected_error.startswith("An API key"):
        base_settings.pop("gemini_api_key")

    with pytest.raises(ValidationError, match=expected_error):
        Settings(
            **base_settings,
            **overrides,
            _env_file=None,
        )


@pytest.mark.parametrize(
    ("provider", "api_key_field"),
    [
        ("gemini", "gemini_api_key"),
        ("coarena", "coarena_api_key"),
    ],
)
def test_production_settings_accept_valid_provider_configuration(
    provider: str,
    api_key_field: str,
) -> None:
    settings = Settings(
        environment="production",
        default_provider=provider,
        **{api_key_field: "test-api-key"},
        trusted_hosts=["api.example.com"],
        cors_origins=["https://app.example.com"],
        _env_file=None,
    )

    assert settings.environment == "production"
    assert settings.default_provider == provider
    assert settings.debug is False
    assert settings.log_level == "INFO"
    assert settings.database_echo is False
    assert settings.trusted_hosts == ["api.example.com"]
    assert settings.cors_origins == ["https://app.example.com"]


def test_development_settings_allow_missing_provider_api_keys() -> None:
    settings = Settings(
        environment="development",
        _env_file=None,
    )

    assert settings.gemini_api_key is None
    assert settings.coarena_api_key is None


def test_testing_settings_allow_debug_mode() -> None:
    settings = Settings(
        environment="testing",
        debug=True,
        log_level="DEBUG",
        _env_file=None,
    )

    assert settings.debug is True
    assert settings.log_level == "DEBUG"
