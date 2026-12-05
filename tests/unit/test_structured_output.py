import pytest
from pydantic import ValidationError

from multi_provider_ai_backend.schemas.structured_output import (
    StructuredChatCompletionOutput,
)


def test_structured_output_accepts_valid_data() -> None:
    output = StructuredChatCompletionOutput(
        content={
            "name": "John Smith",
            "experience_years": 5,
            "skills": ["Python", "Django"],
        },
        provider="gemini",
        model="gemini-2.5-flash",
    )

    assert output.content["name"] == "John Smith"
    assert output.content["experience_years"] == 5
    assert output.provider == "gemini"


def test_structured_output_accepts_nested_data() -> None:
    output = StructuredChatCompletionOutput(
        content={
            "personal_info": {
                "name": "John Smith",
                "email": "john@example.com",
            },
            "skills": ["Python", "Django"],
        },
        provider="coarena",
        model="gpt-6-luna",
    )

    assert output.content["personal_info"]["name"] == "John Smith"


def test_structured_output_rejects_invalid_provider() -> None:
    with pytest.raises(ValidationError):
        StructuredChatCompletionOutput(
            content={"name": "John Smith"},
            provider="openai",
            model="some-model",
        )


def test_structured_output_rejects_empty_model_name() -> None:
    with pytest.raises(ValidationError):
        StructuredChatCompletionOutput(
            content={"name": "John Smith"},
            provider="gemini",
            model="",
        )


def test_structured_output_rejects_extra_fields() -> None:
    with pytest.raises(ValidationError):
        StructuredChatCompletionOutput(
            content={"name": "John Smith"},
            provider="gemini",
            model="gemini-2.5-flash",
            request_id="123",
        )


def test_structured_output_is_immutable() -> None:
    output = StructuredChatCompletionOutput(
        content={"name": "John Smith"},
        provider="gemini",
        model="gemini-2.5-flash",
    )

    with pytest.raises(ValidationError):
        output.provider = "coarena"
