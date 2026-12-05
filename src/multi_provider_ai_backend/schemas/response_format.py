from typing import Literal

from pydantic import BaseModel, ConfigDict

ResponseFormatType = Literal["text", "json"]


class ResponseFormat(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    type: ResponseFormatType = "text"
