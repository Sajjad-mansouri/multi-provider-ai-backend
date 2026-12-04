import pytest
from pydantic import ValidationError

from multi_provider_ai_backend.providers.models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
)


def test_chat_message_creation() -> None:
    message = ChatMessage(role="user", content="Hello")

    assert message.role == "user"
    assert message.content == "Hello"


def test_chat_message_rejects_empty_role() -> None:
    with pytest.raises(ValidationError):
        ChatMessage(role="", content="Hello")


def test_chat_completion_request_creation() -> None:
    request = ChatCompletionRequest(
        messages=(ChatMessage(role="user", content="Hello"),), temperature=0.7, max_tokens=100
    )

    assert len(request.messages) == 1
    assert request.temperature == 0.7
    assert request.max_tokens == 100


def test_chat_completion_request_requires_messages() -> None:
    with pytest.raises(ValidationError):
        ChatCompletionRequest(messages=())


def test_chat_completion_request_rejects_invalid_temperature() -> None:
    with pytest.raises(ValidationError):
        ChatCompletionRequest(
            messages=(ChatMessage(role="user", content="Hello"),),
            temperature=3.0,
        )


def test_chat_completion_request_rejects_invalid_max_tokens() -> None:
    with pytest.raises(ValidationError):
        ChatCompletionRequest(
            messages=(ChatMessage(role="user", content="Hello"),),
            max_tokens=0,
        )


def test_chat_completion_response_creation() -> None:
    response = ChatCompletionResponse(
        content="Hello from AI",
        provider="gemini",
        model="test-model",
    )

    assert response.content == "Hello from AI"
    assert response.provider == "gemini"
    assert response.model == "test-model"


def test_chat_message_is_immutable() -> None:
    message = ChatMessage(
        role="user",
        content="Hello",
    )

    with pytest.raises(ValidationError):
        message.content = "Changed"
