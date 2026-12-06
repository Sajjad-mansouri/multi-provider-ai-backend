from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from multi_provider_ai_backend.providers.models import TokenUsage
from multi_provider_ai_backend.schemas.response_format import ResponseFormat

ChatRole = Literal[
    "system",
    "developer",
    "user",
    "assistant",
]


ChatProvider = Literal[
    "gemini",
    "coarena",
]


class ChatMessageInput(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    role: ChatRole
    content: str


class ChatCompletionInput(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    messages: tuple[ChatMessageInput, ...] = Field(
        min_length=1,
    )
    provider: ChatProvider | None = None
    temperature: float | None = Field(
        default=None,
        ge=0.0,
        le=2.0,
    )
    max_tokens: int | None = Field(
        default=None,
        gt=0,
    )
    response_format: ResponseFormat = Field(
        default_factory=ResponseFormat,
    )


class ChatCompletionOutput(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    content: str | dict[str, Any]
    provider: ChatProvider
    model: str
    usage: TokenUsage | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    estimated_cost: Decimal | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        exclude_if=lambda value: value is None,
    )


class ChatCompletionStreamUsageOutput(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    provider: ChatProvider
    model: str = Field(min_length=1)
    usage: TokenUsage
    estimated_cost: Decimal | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        exclude_if=lambda value: value is None,
    )
