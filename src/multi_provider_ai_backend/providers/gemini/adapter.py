import logging

import httpx

from multi_provider_ai_backend.core.exceptions import (
    ProviderAPIException,
    ServiceUnavailableException,
)
from multi_provider_ai_backend.providers.base import BaseLLMProvider
from multi_provider_ai_backend.providers.models import ChatCompletionRequest, ChatCompletionResponse

logger = logging.getLogger(__name__)


class GeminiProvider(BaseLLMProvider):
    base_url = "https://generativelanguage.googleapis.com/v1beta"

    def __init__(self, api_key: str | None, model: str, http_client: httpx.AsyncClient) -> None:
        super().__init__(model=model)
        if not api_key:
            raise ServiceUnavailableException(message="Gemini API key is not configured.")

        self.api_key = api_key
        self.http_client = http_client

    @property
    def provider_name(self) -> str:
        return "gemini"

    async def generate(
        self,
        request: ChatCompletionRequest,
    ) -> ChatCompletionResponse:
        system_messages = [
            message.content for message in request.messages if message.role == "system"
        ]

        contents = []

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
            raise ValueError("At least one use or assistant message is required.")

        payload: dict[str, object] = {"contents": contents}

        if system_messages:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_messages)}]}

        generation_config: dict[str, object] = {}

        if request.temperature is not None:
            generation_config["temperature"] = request.temperature

        if request.max_tokens is not None:
            generation_config["maxOutputTokens"] = request.max_tokens

        if generation_config:
            payload["generationConfig"] = generation_config

        url = f"{self.base_url}/models/{self.model}:generateContent"

        try:
            response = await self.http_client.post(
                url,
                headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
                json=payload,
            )

            response.raise_for_status()
            response_data = response.json()

        except httpx.HTTPError as exc:
            logger.warning("Gemini API request failed", extra={"error_type": type(exc).__name__})
            raise ProviderAPIException(provider=self.provider_name) from exc

        except ValueError as exc:
            logger.warning(
                "Gemini API returned invalid JSON", extra={"error_type": type(exc).__name__}
            )

            raise ProviderAPIException(provider=self.provider_name) from exc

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
                extra={"error_type": type(exc).__name__},
            )

            raise ProviderAPIException(provider=self.provider_name) from exc

        return ChatCompletionResponse(
            content=generated_text, provider=self.provider_name, model=self.model
        )
