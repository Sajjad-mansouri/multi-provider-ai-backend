from typing import Annotated

from fastapi import Depends

from multi_provider_ai_backend.dependencies.providers import ProviderFactoryDep
from multi_provider_ai_backend.prompts.builder import PromptBuilder
from multi_provider_ai_backend.services.chat import ChatService


def get_chat_service(provider_factory: ProviderFactoryDep) -> ChatService:
    return ChatService(
        provider_factory=provider_factory,
        prompt_builder=PromptBuilder(),
    )


ChatServiceDep = Annotated[ChatService, Depends(get_chat_service)]
