import json
import logging
from collections.abc import AsyncIterator

import httpx
from pydantic import ValidationError

from multi_provider_ai_backend.core.exceptions import (
    ProviderAPIException,
    ServiceUnavailableException,
)
from multi_provider_ai_backend.providers.base import BaseLLMProvider
from multi_provider_ai_backend.providers.models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionStreamChunk,
    ChatCompletionStreamUsage,
    TokenUsage,
)
from multi_provider_ai_backend.providers.sse import iter_sse_data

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

    def _build_payload(
        self,
        request: ChatCompletionRequest,
        *,
        stream: bool = False,
    ) -> dict[str, object]:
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

        if stream:
            payload["stream"] = True

        if request.response_format == "json":
            payload["response_format"] = {
                "type": "json_object",
            }

        if request.temperature is not None:
            payload["temperature"] = request.temperature

        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens

        return payload

    def _build_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    @staticmethod
    def _extract_usage(response_data: object) -> TokenUsage | None:
        if not isinstance(response_data, dict):
            return None

        usage_data = response_data.get("usage")

        if usage_data is None:
            return None

        if not isinstance(usage_data, dict):
            logger.warning(
                "Coarena returned invalid usage metadata",
                extra={
                    "error_type": "InvalidUsageMetadata",
                },
            )
            return None

        prompt_tokens_details = usage_data.get("prompt_tokens_details")

        cached_input_tokens = None

        if isinstance(prompt_tokens_details, dict):
            cached_tokens = prompt_tokens_details.get("cached_tokens")

            if type(cached_tokens) is int and cached_tokens >= 0:
                cached_input_tokens = cached_tokens

        try:
            return TokenUsage(
                input_tokens=usage_data["prompt_tokens"],
                output_tokens=usage_data["completion_tokens"],
                total_tokens=usage_data["total_tokens"],
                cached_input_tokens=cached_input_tokens,
            )

        except (KeyError, TypeError, ValidationError) as exc:
            logger.warning(
                "Coarena returned incomplete or invalid usage metadata",
                extra={
                    "error_type": type(exc).__name__,
                },
            )
            return None

    async def generate(
        self,
        request: ChatCompletionRequest,
    ) -> ChatCompletionResponse:
        payload = self._build_payload(request)

        try:
            response = await self.http_client.post(
                f"{self.base_url}/chat/completions",
                headers=self._build_headers(),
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

        usage = self._extract_usage(response_data)

        return ChatCompletionResponse(
            content=generated_text,
            provider=self.provider_name,
            model=actual_model,
            usage=usage,
        )

    async def stream(
        self,
        request: ChatCompletionRequest,
    ) -> AsyncIterator[ChatCompletionStreamChunk | ChatCompletionStreamUsage]:
        payload = self._build_payload(request, stream=True)

        final_usage: TokenUsage | None = None

        try:
            async with self.http_client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                headers=self._build_headers(),
                json=payload,
            ) as response:
                response.raise_for_status()

                async for event_data in iter_sse_data(response):
                    if event_data == "[DONE]":
                        break

                    try:
                        response_data = json.loads(event_data)

                    except json.JSONDecodeError as exc:
                        logger.warning(
                            "Coarena streaming API returned invalid JSON",
                            extra={
                                "error_type": type(exc).__name__,
                            },
                        )

                        raise ProviderAPIException(
                            provider=self.provider_name,
                            message="Coarena returned an invalid streaming event.",
                            retryable=False,
                        ) from exc

                    if not isinstance(response_data, dict):
                        logger.warning(
                            "Coarena streaming API returned a non-object event",
                        )

                        raise ProviderAPIException(
                            provider=self.provider_name,
                            message="Coarena returned an unexpected streaming event.",
                            retryable=False,
                        )

                    event_usage = self._extract_usage(response_data)

                    if event_usage is not None:
                        final_usage = event_usage

                    try:
                        choices = response_data.get("choices", [])

                        if not choices:
                            continue

                        delta = choices[0].get("delta", {})
                        generated_text = delta.get("content")

                        if generated_text is None:
                            continue

                        if not isinstance(generated_text, str):
                            raise ValueError("Coarena returned an invalid streaming content delta.")

                    except (AttributeError, IndexError, TypeError, ValueError) as exc:
                        logger.warning(
                            "Coarena streaming API returned an unexpected event structure",
                            extra={
                                "error_type": type(exc).__name__,
                            },
                        )

                        raise ProviderAPIException(
                            provider=self.provider_name,
                            message="Coarena returned an unexpected streaming event.",
                            retryable=False,
                        ) from exc

                    if not generated_text:
                        continue

                    yield ChatCompletionStreamChunk(
                        content=generated_text,
                        provider=self.provider_name,
                        model=self.model,
                    )

        except httpx.HTTPStatusError as exc:
            provider_status_code = exc.response.status_code

            logger.warning(
                "Coarena streaming API returned an HTTP error",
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
                "Coarena streaming connection failed",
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
                "Coarena streaming HTTP request failed",
                extra={
                    "error_type": type(exc).__name__,
                },
            )

            raise ProviderAPIException(
                provider=self.provider_name,
                retryable=False,
            ) from exc

        if final_usage is not None:
            yield ChatCompletionStreamUsage(
                provider=self.provider_name,
                model=self.model,
                usage=final_usage,
            )
