from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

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


class ChatCompletionOutput(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    content: str
    provider: ChatProvider
    model: str
