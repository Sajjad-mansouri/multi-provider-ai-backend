from multi_provider_ai_backend.providers.models import TokenUsage
from multi_provider_ai_backend.schemas.chat import ChatCompletionOutput
from multi_provider_ai_backend.schemas.structured_output import (
    StructuredChatCompletionOutput,
)


def test_chat_completion_output_accepts_usage() -> None:
    usage = TokenUsage(
        input_tokens=100,
        output_tokens=50,
        total_tokens=150,
    )

    output = ChatCompletionOutput(
        content="Hello",
        provider="gemini",
        model="gemini-2.5-flash",
        usage=usage,
    )

    assert output.usage is not None
    assert output.usage.input_tokens == 100
    assert output.usage.output_tokens == 50
    assert output.usage.total_tokens == 150


def test_chat_completion_output_allows_missing_usage() -> None:
    output = ChatCompletionOutput(
        content="Hello",
        provider="gemini",
        model="gemini-2.5-flash",
    )

    assert output.usage is None


def test_structured_output_accepts_usage() -> None:
    usage = TokenUsage(
        input_tokens=100,
        output_tokens=50,
        total_tokens=150,
    )

    output = StructuredChatCompletionOutput(
        content={"answer": "Hello"},
        provider="coarena",
        model="gpt-6-luna",
        usage=usage,
    )

    assert output.usage is not None
    assert output.usage.total_tokens == 150


def test_structured_output_allows_missing_usage() -> None:
    output = StructuredChatCompletionOutput(
        content={"answer": "Hello"},
        provider="coarena",
        model="gpt-6-luna",
    )

    assert output.usage is None
