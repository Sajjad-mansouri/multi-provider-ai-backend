import json
import logging
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from multi_provider_ai_backend.core.exceptions import ApplicationException
from multi_provider_ai_backend.dependencies.chat import ChatServiceDep
from multi_provider_ai_backend.dependencies.streaming import StreamingServiceDep
from multi_provider_ai_backend.dependencies.usage import UsageServiceDep
from multi_provider_ai_backend.observability.context import get_request_id
from multi_provider_ai_backend.providers.models import (
    ChatCompletionStreamChunk,
    TokenUsage,
)
from multi_provider_ai_backend.schemas.chat import (
    ChatCompletionInput,
    ChatCompletionOutput,
    ChatCompletionStreamUsageOutput,
)
from multi_provider_ai_backend.services.usage import UsageService

logger = logging.getLogger(__name__)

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


async def _record_usage_safely(
    usage_service: UsageService,
    *,
    request_id: str | None,
    provider: str,
    model: str,
    usage: TokenUsage,
    estimated_cost: Any,
) -> None:
    if request_id is None:
        logger.warning(
            "Skipping usage persistence because request ID is unavailable.",
        )
        return

    await usage_service.record_usage_best_effort(
        request_id=request_id,
        provider=provider,
        model=model,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        total_tokens=usage.total_tokens,
        cached_input_tokens=usage.cached_input_tokens,
        estimated_cost=estimated_cost,
    )


async def _stream_chat_events(
    streaming_service: StreamingServiceDep,
    usage_service: UsageService,
    request: ChatCompletionInput,
    request_id: str | None,
) -> AsyncIterator[str]:
    stream = streaming_service.stream(request)

    try:
        async for event in stream:
            if isinstance(event, ChatCompletionStreamUsageOutput):
                await _record_usage_safely(
                    usage_service,
                    request_id=request_id,
                    provider=event.provider,
                    model=event.model,
                    usage=event.usage,
                    estimated_cost=event.estimated_cost,
                )

                yield _format_sse_event(
                    event="usage",
                    data=event.model_dump(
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
        logger.exception("Unexpected error while streaming chat completion.")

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
    usage_service: UsageServiceDep,
) -> ChatCompletionOutput:
    result = await chat_service.complete(request)

    if result.usage is not None:
        await _record_usage_safely(
            usage_service,
            request_id=get_request_id(),
            provider=result.provider,
            model=result.model,
            usage=result.usage,
            estimated_cost=result.estimated_cost,
        )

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
@router.post(
    "/chat/completions/stream",
    response_class=StreamingResponse,
    tags=["Chat"],
)
async def create_streaming_chat_completion(
    request: ChatCompletionInput,
    streaming_service: StreamingServiceDep,
    usage_service: UsageServiceDep,
) -> StreamingResponse:
    return StreamingResponse(
        content=_stream_chat_events(
            streaming_service=streaming_service,
            usage_service=usage_service,
            request=request,
            request_id=get_request_id(),
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
