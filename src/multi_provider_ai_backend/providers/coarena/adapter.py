import logging

import httpx

from multi_provider_ai_backend.core.exceptions import (
    ProviderAPIException,
    ServiceUnavailableException,
)
from multi_provider_ai_backend.providers.base import BaseLLMProvider
from multi_provider_ai_backend.providers.models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
)

logger = logging.getLogger(__name__)


class CoarenaProvider(BaseLLMProvider):
    base_url = "https://coarena.ai/api/v1"

    def __init__(
        self,
        api_key: str | None,
        model: str,
        http_client: httpx.AsyncClient,
    ) -> None:
        super().__init__(model=model)

        if not api_key:
            raise ServiceUnavailableException(message="Coarena API key is not configured.")

        self.api_key = api_key
        self.http_client = http_client

    @property
    def provider_name(self) -> str:
        return "coarena"

    async def generate(
        self,
        request: ChatCompletionRequest,
    ) -> ChatCompletionResponse:
        for message in request.messages:
            if message.role not in {
                "system",
                "developer",
                "user",
                "assistant",
            }:
                raise ValueError(f"Unsupported Coarena message role: {message.role}")

        payload: dict[str, object] = {
            "model": self.model,
            "messages": [
                {
                    "role": message.role,
                    "content": message.content,
                }
                for message in request.messages
            ],
        }

        if request.response_format == "json":
            payload["response_format"] = {
                "type": "json_object",
            }

        if request.temperature is not None:
            payload["temperature"] = request.temperature

        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens

        try:
            response = await self.http_client.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )

            response.raise_for_status()

        except httpx.HTTPStatusError as exc:
            provider_status_code = exc.response.status_code

            logger.warning(
                "Coarena API returned an HTTP error",
                extra={
                    "provider_status_code": provider_status_code,
                },
            )

            raise ProviderAPIException(
                provider=self.provider_name,
                provider_status_code=provider_status_code,
                retry_after=exc.response.headers.get("Retry-After"),
            ) from exc

        except (httpx.TimeoutException, httpx.TransportError) as exc:
            logger.warning(
                "Coarena API connection failed",
                extra={
                    "error_type": type(exc).__name__,
                },
            )

            raise ProviderAPIException(
                provider=self.provider_name,
                retryable=True,
            ) from exc

        except httpx.HTTPError as exc:
            logger.warning(
                "Coarena HTTP request failed",
                extra={
                    "error_type": type(exc).__name__,
                },
            )

            raise ProviderAPIException(
                provider=self.provider_name,
                retryable=False,
            ) from exc

        try:
            response_data = response.json()

        except ValueError as exc:
            logger.warning(
                "Coarena API returned invalid JSON",
                extra={
                    "error_type": type(exc).__name__,
                },
            )

            raise ProviderAPIException(
                provider=self.provider_name,
                message="Coarena returned an invalid JSON response.",
                retryable=False,
            ) from exc

        try:
            choices = response_data["choices"]
            message = choices[0]["message"]
            generated_text = message["content"]

            if not isinstance(generated_text, str) or not generated_text:
                raise ValueError("Coarena returned an empty or invalid text response.")

            actual_model = response_data.get("model", self.model)

            if not isinstance(actual_model, str):
                raise ValueError("Coarena returned an invalid model name.")

        except (KeyError, IndexError, TypeError, ValueError) as exc:
            logger.warning(
                "Coarena API returned an unexpected response structure",
                extra={
                    "error_type": type(exc).__name__,
                },
            )

            raise ProviderAPIException(
                provider=self.provider_name,
                message="Coarena returned an unexpected response structure.",
                retryable=False,
            ) from exc

        return ChatCompletionResponse(
            content=generated_text,
            provider=self.provider_name,
            model=actual_model,
        )
