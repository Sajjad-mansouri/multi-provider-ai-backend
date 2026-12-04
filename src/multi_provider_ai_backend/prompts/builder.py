from multi_provider_ai_backend.prompts.models import PromptTemplate
from multi_provider_ai_backend.prompts.templates.chat import CHAT_PROMPT_V1
from multi_provider_ai_backend.providers.models import ChatMessage


class PromptBuilder:
    def __init__(self, default_template: PromptTemplate = CHAT_PROMPT_V1) -> None:
        self.default_template = default_template

    def build(
        self, messages: tuple[ChatMessage, ...], template: PromptTemplate | None = None
    ) -> tuple[ChatMessage, ...]:
        selected_template = template or self.default_template

        has_instruction = any(message.role in {"system", "developer"} for message in messages)

        if has_instruction:
            return messages

        system_message = ChatMessage(role="system", content=selected_template.system_instruction)

        return (system_message, *messages)
