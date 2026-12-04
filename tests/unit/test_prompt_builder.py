import pytest

from multi_provider_ai_backend.prompts.builder import PromptBuilder
from multi_provider_ai_backend.prompts.models import PromptTemplate
from multi_provider_ai_backend.providers.models import ChatMessage


def test_prompt_builder_adds_default_system_instruction() -> None:
    builder = PromptBuilder()

    messages = (
        ChatMessage(
            role="user",
            content="Explain FastAPI.",
        ),
    )

    result = builder.build(messages)

    assert len(result) == 2
    assert result[0].role == "system"
    assert result[0].content == builder.default_template.system_instruction
    assert result[1] == messages[0]


def test_prompt_builder_preserves_existing_system_message() -> None:
    builder = PromptBuilder()

    messages = (
        ChatMessage(
            role="system",
            content="Answer only in English.",
        ),
        ChatMessage(
            role="user",
            content="Explain FastAPI.",
        ),
    )

    result = builder.build(messages)

    assert result == messages


def test_prompt_builder_preserves_existing_developer_message() -> None:
    builder = PromptBuilder()

    messages = (
        ChatMessage(
            role="developer",
            content="Use simple language.",
        ),
        ChatMessage(
            role="user",
            content="Explain FastAPI.",
        ),
    )

    result = builder.build(messages)

    assert result == messages


def test_prompt_builder_uses_explicit_template() -> None:
    custom_template = PromptTemplate(
        name="technical-chat",
        version="2.0.0",
        system_instruction="Answer as a senior backend engineer.",
    )

    builder = PromptBuilder()

    messages = (
        ChatMessage(
            role="user",
            content="Explain dependency injection.",
        ),
    )

    result = builder.build(
        messages=messages,
        template=custom_template,
    )

    assert result[0].content == ("Answer as a senior backend engineer.")


def test_prompt_builder_does_not_modify_original_messages() -> None:
    builder = PromptBuilder()

    messages = (
        ChatMessage(
            role="user",
            content="Hello",
        ),
    )

    result = builder.build(messages)

    assert len(messages) == 1
    assert len(result) == 2


@pytest.mark.parametrize(
    ("name", "version", "instruction"),
    [
        ("", "1.0.0", "Be helpful."),
        ("chat", "", "Be helpful."),
        ("chat", "1.0.0", ""),
    ],
)
def test_prompt_template_rejects_empty_values(
    name: str,
    version: str,
    instruction: str,
) -> None:
    with pytest.raises(ValueError):
        PromptTemplate(
            name=name,
            version=version,
            system_instruction=instruction,
        )
