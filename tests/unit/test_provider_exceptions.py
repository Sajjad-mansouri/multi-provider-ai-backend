import pytest

from multi_provider_ai_backend.core.exceptions import ProviderAPIException


@pytest.mark.parametrize(
    ("status_code", "expected_retryable"),
    [
        (408, True),
        (429, True),
        (500, True),
        (502, True),
        (503, True),
        (504, True),
        (400, False),
        (401, False),
        (402, False),
        (403, False),
        (404, False),
    ],
)
def test_provider_exception_retryability(
    status_code: int,
    expected_retryable: bool,
) -> None:
    exception = ProviderAPIException(
        provider="coarena",
        provider_status_code=status_code,
    )

    assert exception.status_code == 502
    assert exception.provider_status_code == status_code
    assert exception.retryable is expected_retryable


def test_provider_exception_can_be_explicitly_retryable() -> None:
    exception = ProviderAPIException(
        provider="coarena",
        retryable=True,
    )

    assert exception.provider_status_code is None
    assert exception.retryable is True


def test_provider_exception_can_be_explicitly_non_retryable() -> None:
    exception = ProviderAPIException(
        provider="coarena",
        provider_status_code=503,
        retryable=False,
    )

    assert exception.retryable is False


def test_provider_exception_preserves_provider_information() -> None:
    exception = ProviderAPIException(
        provider="coarena",
        provider_status_code=429,
    )

    assert exception.provider == "coarena"
    assert exception.details == {
        "provider": "coarena",
        "provider_status_code": 429,
    }


def test_provider_exception_has_standard_exception_message() -> None:
    exception = ProviderAPIException(provider="coarena")

    assert str(exception) == "The AI provider request failed."
