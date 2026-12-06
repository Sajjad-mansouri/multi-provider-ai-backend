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


class GeminiProvider(BaseLLMProvider):
    base_url = "https://generativelanguage.googleapis.com/v1beta"

    def __init__(
        self,
        api_key: str | None,
        model: str,
        http_client: httpx.AsyncClient,
    ) -> None:
        super().__init__(model=model)

        if not api_key:
            raise ServiceUnavailableException(message="Gemini API key is not configured.")

        self.api_key = api_key
        self.http_client = http_client

    @property
    def provider_name(self) -> str:
        return "gemini"

    def _build_payload(
        self,
        request: ChatCompletionRequest,
    ) -> dict[str, object]:
        system_messages = [
            message.content for message in request.messages if message.role == "system"
        ]

        contents: list[dict[str, object]] = []

        for message in request.messages:
            if message.role == "system":
                continue

            if message.role not in {"user", "assistant"}:
                raise ValueError(f"Unsupported Gemini message role: {message.role}")

            role = "model" if message.role == "assistant" else "user"

            contents.append(
                {
                    "role": role,
                    "parts": [{"text": message.content}],
                }
            )

        if not contents:
            raise ValueError("At least one user or assistant message is required.")

        payload: dict[str, object] = {
            "contents": contents,
        }

        if system_messages:
            payload["systemInstruction"] = {
                "parts": [
                    {
                        "text": "\n\n".join(system_messages),
                    }
                ],
            }

        generation_config: dict[str, object] = {}

        if request.temperature is not None:
            generation_config["temperature"] = request.temperature

        if request.max_tokens is not None:
            generation_config["maxOutputTokens"] = request.max_tokens

        if request.response_format == "json":
            generation_config["responseMimeType"] = "application/json"

        if generation_config:
            payload["generationConfig"] = generation_config

        return payload

    def _build_headers(self) -> dict[str, str]:
        return {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }

    @staticmethod
    def _extract_usage(response_data: object) -> TokenUsage | None:
        if not isinstance(response_data, dict):
            return None

        usage_metadata = response_data.get("usageMetadata")

        if usage_metadata is None:
            return None

        if not isinstance(usage_metadata, dict):
            logger.warning(
                "Gemini returned invalid usage metadata",
                extra={
                    "error_type": "InvalidUsageMetadata",
                },
            )
            return None

        thoughts_tokens = usage_metadata.get("thoughtsTokenCount", 0)

        if type(thoughts_tokens) is not int or thoughts_tokens < 0:
            thoughts_tokens = 0

        cached_input_tokens = usage_metadata.get("cachedContentTokenCount")

        if type(cached_input_tokens) is not int or cached_input_tokens < 0:
            cached_input_tokens = None

        try:
            return TokenUsage(
                input_tokens=usage_metadata["promptTokenCount"],
                output_tokens=(usage_metadata["candidatesTokenCount"] + thoughts_tokens),
                total_tokens=usage_metadata["totalTokenCount"],
                cached_input_tokens=cached_input_tokens,
            )

        except (KeyError, TypeError, ValidationError) as exc:
            logger.warning(
                "Gemini returned incomplete or invalid usage metadata",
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
        url = f"{self.base_url}/models/{self.model}:generateContent"

        try:
            response = await self.http_client.post(
                url,
                headers=self._build_headers(),
                json=payload,
            )

            response.raise_for_status()

        except httpx.HTTPStatusError as exc:
            provider_status_code = exc.response.status_code

            logger.warning(
                "Gemini API returned an HTTP error",
                extra={
                    "provider_status_code": provider_status_code,
                },
            )

            raise ProviderAPIException(
                provider=self.provider_name,
                provider_status_code=provider_status_code,
            ) from exc

        except (httpx.TimeoutException, httpx.TransportError) as exc:
            logger.warning(
                "Gemini API connection failed",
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
                "Gemini HTTP request failed",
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
                "Gemini API returned invalid JSON",
                extra={
                    "error_type": type(exc).__name__,
                },
            )

            raise ProviderAPIException(
                provider=self.provider_name,
                message="Gemini returned an invalid JSON response.",
                retryable=False,
            ) from exc

        try:
            candidates = response_data["candidates"]
            parts = candidates[0]["content"]["parts"]

            generated_text = "".join(
                part["text"] for part in parts if isinstance(part.get("text"), str)
            )

            if not generated_text:
                raise ValueError("Gemini returned an empty text response.")

        except (KeyError, IndexError, TypeError, ValueError) as exc:
            logger.warning(
                "Gemini API returned an unexpected response structure",
                extra={
                    "error_type": type(exc).__name__,
                },
            )

            raise ProviderAPIException(
                provider=self.provider_name,
                message="Gemini returned an unexpected response structure.",
                retryable=False,
            ) from exc

        usage = self._extract_usage(response_data)

        return ChatCompletionResponse(
            content=generated_text,
            provider=self.provider_name,
            model=self.model,
            usage=usage,
        )

    async def stream(
        self,
        request: ChatCompletionRequest,
    ) -> AsyncIterator[ChatCompletionStreamChunk | ChatCompletionStreamUsage]:
        payload = self._build_payload(request)
        url = f"{self.base_url}/models/{self.model}:streamGenerateContent"

        final_usage: TokenUsage | None = None

        try:
            async with self.http_client.stream(
                "POST",
                url,
                params={"alt": "sse"},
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
                            "Gemini streaming API returned invalid JSON",
                            extra={
                                "error_type": type(exc).__name__,
                            },
                        )

                        raise ProviderAPIException(
                            provider=self.provider_name,
                            message="Gemini returned an invalid streaming event.",
                            retryable=False,
                        ) from exc

                    if not isinstance(response_data, dict):
                        logger.warning(
                            "Gemini streaming API returned a non-object event",
                        )

                        raise ProviderAPIException(
                            provider=self.provider_name,
                            message="Gemini returned an unexpected streaming event.",
                            retryable=False,
                        )

                    event_usage = self._extract_usage(response_data)

                    if event_usage is not None:
                        final_usage = event_usage

                    candidates = response_data.get("candidates", [])

                    if not candidates:
                        if event_usage is not None:
                            continue

                        logger.warning(
                            "Gemini streaming API returned an event without candidates",
                        )

                        raise ProviderAPIException(
                            provider=self.provider_name,
                            message="Gemini returned an unexpected streaming event.",
                            retryable=False,
                        )

                    try:
                        parts = candidates[0]["content"]["parts"]

                        generated_text = "".join(
                            part["text"] for part in parts if isinstance(part.get("text"), str)
                        )

                    except (KeyError, IndexError, TypeError, AttributeError) as exc:
                        logger.warning(
                            "Gemini streaming API returned an unexpected event structure",
                            extra={
                                "error_type": type(exc).__name__,
                            },
                        )

                        raise ProviderAPIException(
                            provider=self.provider_name,
                            message="Gemini returned an unexpected streaming event.",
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
                "Gemini streaming API returned an HTTP error",
                extra={
                    "provider_status_code": provider_status_code,
                },
            )

            raise ProviderAPIException(
                provider=self.provider_name,
                provider_status_code=provider_status_code,
            ) from exc

        except (httpx.TimeoutException, httpx.TransportError) as exc:
            logger.warning(
                "Gemini streaming connection failed",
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
                "Gemini streaming HTTP request failed",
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
