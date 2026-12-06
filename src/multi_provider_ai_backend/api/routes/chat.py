import json
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from multi_provider_ai_backend.core.exceptions import ApplicationException
from multi_provider_ai_backend.dependencies.chat import ChatServiceDep
from multi_provider_ai_backend.dependencies.streaming import StreamingServiceDep
from multi_provider_ai_backend.providers.models import (
    ChatCompletionStreamChunk,
    ChatCompletionStreamUsage,
)
from multi_provider_ai_backend.schemas.chat import (
    ChatCompletionInput,
    ChatCompletionOutput,
    ChatCompletionStreamUsageOutput,
)

router = APIRouter()


def _format_sse_event(
    event: str,
    data: dict[str, Any],
) -> str:
    serialized_data = json.dumps(
        data,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    return f"event: {event}\ndata: {serialized_data}\n\n"


async def _stream_chat_events(
    streaming_service: StreamingServiceDep,
    request: ChatCompletionInput,
) -> AsyncIterator[str]:
    stream = streaming_service.stream(request)

    try:
        async for event in stream:
            if isinstance(event, ChatCompletionStreamUsage):
                usage_output = ChatCompletionStreamUsageOutput(
                    provider=event.provider,
                    model=event.model,
                    usage=event.usage,
                )

                yield _format_sse_event(
                    event="usage",
                    data=usage_output.model_dump(
                        mode="json",
                        exclude_none=True,
                    ),
                )

            elif isinstance(event, ChatCompletionStreamChunk):
                yield _format_sse_event(
                    event="chunk",
                    data=event.model_dump(mode="json"),
                )

        yield _format_sse_event(
            event="done",
            data={"status": "completed"},
        )

    except ApplicationException as exc:
        yield _format_sse_event(
            event="error",
            data={
                "code": exc.code,
                "message": exc.message,
            },
        )

    except Exception:
        yield _format_sse_event(
            event="error",
            data={
                "code": "INTERNAL_STREAM_ERROR",
                "message": "An unexpected error occurred while streaming the response.",
            },
        )

    finally:
        await stream.aclose()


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
        usage=result.usage,
        estimated_cost=result.estimated_cost,
    )


@router.post(
    "/chat/completions/stream",
    response_class=StreamingResponse,
    tags=["Chat"],
)
async def create_streaming_chat_completion(
    request: ChatCompletionInput,
    streaming_service: StreamingServiceDep,
) -> StreamingResponse:
    return StreamingResponse(
        content=_stream_chat_events(
            streaming_service=streaming_service,
            request=request,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
