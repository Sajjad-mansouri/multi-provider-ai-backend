from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ProviderResponseFormat = Literal["text", "json"]


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    role: str = Field(min_length=1)
    content: str


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    messages: tuple[ChatMessage, ...] = Field(min_length=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, gt=0)
    response_format: ProviderResponseFormat = "text"


class TokenUsage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    cached_input_tokens: int | None = Field(default=None, ge=0)


class ChatCompletionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    content: str
    provider: str
    model: str
    usage: TokenUsage | None = None


class ChatCompletionStreamChunk(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    content: str
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)


class ChatCompletionStreamUsage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    usage: TokenUsage


ChatCompletionStreamEvent = ChatCompletionStreamChunk | ChatCompletionStreamUsage
