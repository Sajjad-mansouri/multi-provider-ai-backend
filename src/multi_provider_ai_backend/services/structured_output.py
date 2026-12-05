import json
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from multi_provider_ai_backend.core.exceptions import (
    StructuredOutputParsingException,
    StructuredOutputValidationException,
)

T = TypeVar("T", bound=BaseModel)


class JSONOutputParser:
    def parse_object(self, raw_content: str) -> dict[str, Any]:
        try:
            parsed_data = json.loads(raw_content)
        except (json.JSONDecodeError, TypeError) as exc:
            raise StructuredOutputParsingException() from exc

        if not isinstance(parsed_data, dict):
            raise StructuredOutputParsingException(
                message="The AI provider response must be a JSON object."
            )

        return parsed_data

    def parse_and_validate(
        self,
        raw_content: str,
        output_schema: type[T],
    ) -> T:
        parsed_data = self.parse_object(raw_content)

        try:
            return output_schema.model_validate(parsed_data)
        except ValidationError as exc:
            raise StructuredOutputValidationException() from exc
