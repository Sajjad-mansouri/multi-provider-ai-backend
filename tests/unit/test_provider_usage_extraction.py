import pytest

from multi_provider_ai_backend.providers.coarena.adapter import CoarenaProvider
from multi_provider_ai_backend.providers.gemini.adapter import GeminiProvider


@pytest.mark.parametrize(
    ("response_data", "expected_input", "expected_output", "expected_total"),
    [
        (
            {
                "usageMetadata": {
                    "promptTokenCount": 100,
                    "candidatesTokenCount": 50,
                    "totalTokenCount": 150,
                },
            },
            100,
            50,
            150,
        ),
        (
            {
                "usageMetadata": {
                    "promptTokenCount": 100,
                    "candidatesTokenCount": 50,
                    "thoughtsTokenCount": 20,
                    "totalTokenCount": 170,
                },
            },
            100,
            70,
            170,
        ),
    ],
)
def test_gemini_extracts_token_usage(
    response_data: dict[str, object],
    expected_input: int,
    expected_output: int,
    expected_total: int,
) -> None:
    usage = GeminiProvider._extract_usage(response_data)

    assert usage is not None
    assert usage.input_tokens == expected_input
    assert usage.output_tokens == expected_output
    assert usage.total_tokens == expected_total


def test_gemini_extracts_cached_input_tokens() -> None:
    response_data = {
        "usageMetadata": {
            "promptTokenCount": 100,
            "candidatesTokenCount": 50,
            "totalTokenCount": 150,
            "cachedContentTokenCount": 30,
        },
    }

    usage = GeminiProvider._extract_usage(response_data)

    assert usage is not None
    assert usage.cached_input_tokens == 30


def test_gemini_returns_none_when_usage_is_missing() -> None:
    response_data = {
        "candidates": [],
    }

    usage = GeminiProvider._extract_usage(response_data)

    assert usage is None


def test_gemini_returns_none_when_required_usage_is_missing() -> None:
    response_data = {
        "usageMetadata": {
            "promptTokenCount": 100,
            "candidatesTokenCount": 50,
        },
    }

    usage = GeminiProvider._extract_usage(response_data)

    assert usage is None


def test_gemini_ignores_invalid_optional_usage_fields() -> None:
    response_data = {
        "usageMetadata": {
            "promptTokenCount": 100,
            "candidatesTokenCount": 50,
            "totalTokenCount": 150,
            "thoughtsTokenCount": "invalid",
            "cachedContentTokenCount": "invalid",
        },
    }

    usage = GeminiProvider._extract_usage(response_data)

    assert usage is not None
    assert usage.input_tokens == 100
    assert usage.output_tokens == 50
    assert usage.total_tokens == 150
    assert usage.cached_input_tokens is None


def test_gemini_returns_none_for_invalid_usage_metadata() -> None:
    response_data = {
        "usageMetadata": "invalid",
    }

    usage = GeminiProvider._extract_usage(response_data)

    assert usage is None


def test_coarena_extracts_token_usage() -> None:
    response_data = {
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150,
        },
    }

    usage = CoarenaProvider._extract_usage(response_data)

    assert usage is not None
    assert usage.input_tokens == 100
    assert usage.output_tokens == 50
    assert usage.total_tokens == 150
    assert usage.cached_input_tokens is None


def test_coarena_extracts_cached_input_tokens() -> None:
    response_data = {
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150,
            "prompt_tokens_details": {
                "cached_tokens": 30,
            },
        },
    }

    usage = CoarenaProvider._extract_usage(response_data)

    assert usage is not None
    assert usage.cached_input_tokens == 30


def test_coarena_returns_none_when_usage_is_missing() -> None:
    response_data = {
        "choices": [],
    }

    usage = CoarenaProvider._extract_usage(response_data)

    assert usage is None


def test_coarena_returns_none_when_required_usage_is_missing() -> None:
    response_data = {
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 50,
        },
    }

    usage = CoarenaProvider._extract_usage(response_data)

    assert usage is None


def test_coarena_ignores_invalid_optional_cached_tokens() -> None:
    response_data = {
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150,
            "prompt_tokens_details": {
                "cached_tokens": "invalid",
            },
        },
    }

    usage = CoarenaProvider._extract_usage(response_data)

    assert usage is not None
    assert usage.cached_input_tokens is None


def test_coarena_returns_none_for_invalid_usage_metadata() -> None:
    response_data = {
        "usage": "invalid",
    }

    usage = CoarenaProvider._extract_usage(response_data)

    assert usage is None
