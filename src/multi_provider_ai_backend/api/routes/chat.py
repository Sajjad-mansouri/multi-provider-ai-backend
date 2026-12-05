from fastapi import APIRouter

from multi_provider_ai_backend.dependencies.chat import ChatServiceDep
from multi_provider_ai_backend.schemas.chat import (
    ChatCompletionInput,
    ChatCompletionOutput,
)

router = APIRouter()


@router.post(
    "/chat/completions",
    response_model=ChatCompletionOutput,
    tags=["Chat"],
)
async def create_chat_completion(
    request: ChatCompletionInput,
    chat_service: ChatServiceDep,
) -> ChatCompletionOutput:
    result = await chat_service.complete(request)

    return ChatCompletionOutput(
        content=result.content,
        provider=result.provider,
        model=result.model,
    )
