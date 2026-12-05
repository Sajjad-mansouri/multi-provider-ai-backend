import pytest
from pydantic import ValidationError

from multi_provider_ai_backend.providers.models import (
    ChatCompletionRequest,
    ChatMessage,
)


def test_provider_request_defaults_to_text_format() -> None:
    request = ChatCompletionRequest(
        messages=(ChatMessage(role="user", content="Hello"),),
    )

    assert request.response_format == "text"


def test_provider_request_accepts_json_format() -> None:
    request = ChatCompletionRequest(
        messages=(ChatMessage(role="user", content="Extract the name."),),
        response_format="json",
    )

    assert request.response_format == "json"


def test_provider_request_accepts_explicit_text_format() -> None:
    request = ChatCompletionRequest(
        messages=(ChatMessage(role="user", content="Explain FastAPI."),),
        response_format="text",
    )

    assert request.response_format == "text"


def test_provider_request_rejects_unsupported_format() -> None:
    with pytest.raises(ValidationError):
        ChatCompletionRequest(
            messages=(ChatMessage(role="user", content="Hello"),),
            response_format="xml",
        )


def test_provider_request_remains_immutable() -> None:
    request = ChatCompletionRequest(
        messages=(ChatMessage(role="user", content="Hello"),),
    )

    with pytest.raises(ValidationError):
        request.response_format = "json"
