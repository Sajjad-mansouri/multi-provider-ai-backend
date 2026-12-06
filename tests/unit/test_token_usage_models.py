import pytest
from pydantic import ValidationError

from multi_provider_ai_backend.providers.models import (
    ChatCompletionResponse,
    TokenUsage,
)


def test_token_usage_accepts_valid_values() -> None:
    usage = TokenUsage(
        input_tokens=100,
        output_tokens=50,
        total_tokens=150,
        cached_input_tokens=20,
    )

    assert usage.input_tokens == 100
    assert usage.output_tokens == 50
    assert usage.total_tokens == 150
    assert usage.cached_input_tokens == 20


def test_token_usage_allows_missing_cached_tokens() -> None:
    usage = TokenUsage(
        input_tokens=100,
        output_tokens=50,
        total_tokens=150,
    )

    assert usage.cached_input_tokens is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("input_tokens", -1),
        ("output_tokens", -1),
        ("total_tokens", -1),
        ("cached_input_tokens", -1),
    ],
)
def test_token_usage_rejects_negative_values(
    field: str,
    value: int,
) -> None:
    usage_data = {
        "input_tokens": 100,
        "output_tokens": 50,
        "total_tokens": 150,
        "cached_input_tokens": 20,
    }
    usage_data[field] = value

    with pytest.raises(ValidationError):
        TokenUsage(**usage_data)


def test_token_usage_is_immutable() -> None:
    usage = TokenUsage(
        input_tokens=100,
        output_tokens=50,
        total_tokens=150,
    )

    with pytest.raises(ValidationError):
        usage.input_tokens = 200  # type: ignore[misc]


def test_chat_completion_response_allows_missing_usage() -> None:
    response = ChatCompletionResponse(
        content="Hello",
        provider="gemini",
        model="gemini-2.5-flash",
    )

    assert response.usage is None


def test_chat_completion_response_accepts_token_usage() -> None:
    response = ChatCompletionResponse(
        content="Hello",
        provider="gemini",
        model="gemini-2.5-flash",
        usage=TokenUsage(
            input_tokens=10,
            output_tokens=5,
            total_tokens=15,
        ),
    )

    assert response.usage is not None
    assert response.usage.total_tokens == 15
