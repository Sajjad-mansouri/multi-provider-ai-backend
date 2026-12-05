import json

import httpx
import pytest

from multi_provider_ai_backend.providers.coarena.adapter import CoarenaProvider
from multi_provider_ai_backend.providers.gemini.adapter import GeminiProvider
from multi_provider_ai_backend.providers.models import (
    ChatCompletionRequest,
    ChatMessage,
)


@pytest.mark.asyncio
async def test_gemini_sends_json_response_format() -> None:
    captured_payload: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_payload.update(json.loads(request.content))

        return httpx.Response(
            status_code=200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": '{"name": "John"}',
                                }
                            ]
                        }
                    }
                ]
            },
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
    ) as http_client:
        provider = GeminiProvider(
            api_key="test-api-key",
            model="gemini-test-model",
            http_client=http_client,
        )

        request = ChatCompletionRequest(
            messages=(
                ChatMessage(
                    role="user",
                    content="Extract the name.",
                ),
            ),
            response_format="json",
        )

        response = await provider.generate(request)

    generation_config = captured_payload["generationConfig"]

    assert generation_config["responseMimeType"] == "application/json"
    assert response.content == '{"name": "John"}'


@pytest.mark.asyncio
async def test_gemini_does_not_send_json_format_for_text_requests() -> None:
    captured_payload: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_payload.update(json.loads(request.content))

        return httpx.Response(
            status_code=200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": "Hello!",
                                }
                            ]
                        }
                    }
                ]
            },
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
    ) as http_client:
        provider = GeminiProvider(
            api_key="test-api-key",
            model="gemini-test-model",
            http_client=http_client,
        )

        request = ChatCompletionRequest(
            messages=(
                ChatMessage(
                    role="user",
                    content="Say hello.",
                ),
            ),
        )

        response = await provider.generate(request)

    assert "generationConfig" not in captured_payload
    assert response.content == "Hello!"


@pytest.mark.asyncio
async def test_coarena_sends_json_response_format() -> None:
    captured_payload: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_payload.update(json.loads(request.content))

        return httpx.Response(
            status_code=200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": '{"name": "John"}',
                        }
                    }
                ],
                "model": "coarena-test-model",
            },
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
    ) as http_client:
        provider = CoarenaProvider(
            api_key="test-api-key",
            model="coarena-test-model",
            http_client=http_client,
        )

        request = ChatCompletionRequest(
            messages=(
                ChatMessage(
                    role="user",
                    content="Extract the name.",
                ),
            ),
            response_format="json",
        )

        response = await provider.generate(request)

    assert captured_payload["response_format"] == {
        "type": "json_object",
    }
    assert response.content == '{"name": "John"}'


@pytest.mark.asyncio
async def test_coarena_does_not_send_json_format_for_text_requests() -> None:
    captured_payload: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_payload.update(json.loads(request.content))

        return httpx.Response(
            status_code=200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "Hello!",
                        }
                    }
                ],
                "model": "coarena-test-model",
            },
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
    ) as http_client:
        provider = CoarenaProvider(
            api_key="test-api-key",
            model="coarena-test-model",
            http_client=http_client,
        )

        request = ChatCompletionRequest(
            messages=(
                ChatMessage(
                    role="user",
                    content="Say hello.",
                ),
            ),
        )

        response = await provider.generate(request)

    assert "response_format" not in captured_payload
    assert response.content == "Hello!"
