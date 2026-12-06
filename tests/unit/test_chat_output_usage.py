from decimal import Decimal

from multi_provider_ai_backend.providers.models import TokenUsage
from multi_provider_ai_backend.schemas.chat import (
    ChatCompletionOutput,
    ChatCompletionStreamUsageOutput,
)
from multi_provider_ai_backend.schemas.structured_output import (
    StructuredChatCompletionOutput,
)


def test_chat_completion_output_accepts_usage_and_cost() -> None:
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
        estimated_cost=Decimal("0.0003"),
    )

    assert output.usage is not None
    assert output.usage.input_tokens == 100
    assert output.usage.output_tokens == 50
    assert output.usage.total_tokens == 150
    assert output.estimated_cost == Decimal("0.0003")


def test_chat_completion_output_allows_missing_usage_and_cost() -> None:
    output = ChatCompletionOutput(
        content="Hello",
        provider="gemini",
        model="gemini-2.5-flash",
    )

    assert output.usage is None
    assert output.estimated_cost is None

    assert "usage" not in output.model_dump()
    assert "estimated_cost" not in output.model_dump()


def test_structured_output_accepts_usage_and_cost() -> None:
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
        estimated_cost=Decimal("0.0003"),
    )

    assert output.usage is not None
    assert output.usage.total_tokens == 150
    assert output.estimated_cost == Decimal("0.0003")


def test_structured_output_allows_missing_usage_and_cost() -> None:
    output = StructuredChatCompletionOutput(
        content={"answer": "Hello"},
        provider="coarena",
        model="gpt-6-luna",
    )

    assert output.usage is None
    assert output.estimated_cost is None

    assert "usage" not in output.model_dump()
    assert "estimated_cost" not in output.model_dump()


def test_stream_usage_output_accepts_estimated_cost() -> None:
    usage = TokenUsage(
        input_tokens=100,
        output_tokens=50,
        total_tokens=150,
    )

    output = ChatCompletionStreamUsageOutput(
        provider="coarena",
        model="gpt-6-luna",
        usage=usage,
        estimated_cost=Decimal("0.0003"),
    )

    assert output.provider == "coarena"
    assert output.model == "gpt-6-luna"
    assert output.usage == usage
    assert output.estimated_cost == Decimal("0.0003")


def test_stream_usage_output_omits_missing_estimated_cost() -> None:
    output = ChatCompletionStreamUsageOutput(
        provider="gemini",
        model="gemini-2.5-flash",
        usage=TokenUsage(
            input_tokens=100,
            output_tokens=50,
            total_tokens=150,
        ),
    )

    assert output.estimated_cost is None
    assert "estimated_cost" not in output.model_dump()
