import json

import httpx
import pytest

from multi_provider_ai_backend.core.exceptions import (
    ProviderAPIException,
    ServiceUnavailableException,
)
from multi_provider_ai_backend.providers.coarena.adapter import CoarenaProvider
from multi_provider_ai_backend.providers.models import (
    ChatCompletionRequest,
    ChatMessage,
)


@pytest.mark.asyncio
async def test_coarena_provider_sends_correct_request() -> None:
    captured_request: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_request["url"] = str(request.url)
        captured_request["headers"] = dict(request.headers)
        captured_request["body"] = json.loads(request.content)

        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "model": "gpt-6-luna",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Hello from Coarena",
                        },
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    transport = httpx.MockTransport(handler)

    async with httpx.AsyncClient(transport=transport) as client:
        provider = CoarenaProvider(
            api_key="test-coarena-key",
            model="gpt-6-luna",
            http_client=client,
        )

        request = ChatCompletionRequest(
            messages=(
                ChatMessage(role="system", content="Be concise."),
                ChatMessage(role="user", content="Hello"),
            ),
            temperature=0.5,
            max_tokens=100,
        )

        result = await provider.generate(request)

    assert result.content == "Hello from Coarena"
    assert result.provider == "coarena"
    assert result.model == "gpt-6-luna"

    assert captured_request["url"] == ("https://coarena.ai/api/v1/chat/completions")

    headers = captured_request["headers"]
    assert isinstance(headers, dict)
    assert headers["authorization"] == "Bearer test-coarena-key"

    body = captured_request["body"]
    assert isinstance(body, dict)
    assert body["model"] == "gpt-6-luna"
    assert body["messages"] == [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Hello"},
    ]
    assert body["temperature"] == 0.5
    assert body["max_tokens"] == 100


@pytest.mark.asyncio
async def test_coarena_provider_uses_actual_response_model() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "different-model",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Routed response",
                        }
                    }
                ],
            },
        )

    transport = httpx.MockTransport(handler)

    async with httpx.AsyncClient(transport=transport) as client:
        provider = CoarenaProvider(
            api_key="test-key",
            model="gpt-6-luna",
            http_client=client,
        )

        request = ChatCompletionRequest(
            messages=(ChatMessage(role="user", content="Hello"),),
        )

        result = await provider.generate(request)

    assert result.model == "different-model"


@pytest.mark.asyncio
async def test_coarena_provider_rejects_missing_api_key() -> None:
    async with httpx.AsyncClient() as client:
        with pytest.raises(ServiceUnavailableException):
            CoarenaProvider(
                api_key=None,
                model="gpt-6-luna",
                http_client=client,
            )


@pytest.mark.asyncio
async def test_coarena_provider_handles_http_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={
                "error": {
                    "message": "Invalid API key",
                }
            },
        )

    transport = httpx.MockTransport(handler)

    async with httpx.AsyncClient(transport=transport) as client:
        provider = CoarenaProvider(
            api_key="invalid-key",
            model="gpt-6-luna",
            http_client=client,
        )

        request = ChatCompletionRequest(
            messages=(ChatMessage(role="user", content="Hello"),),
        )

        with pytest.raises(ProviderAPIException):
            await provider.generate(request)


@pytest.mark.asyncio
async def test_coarena_provider_handles_unexpected_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"unexpected": "response"},
        )

    transport = httpx.MockTransport(handler)

    async with httpx.AsyncClient(transport=transport) as client:
        provider = CoarenaProvider(
            api_key="test-key",
            model="gpt-6-luna",
            http_client=client,
        )

        request = ChatCompletionRequest(
            messages=(ChatMessage(role="user", content="Hello"),),
        )

        with pytest.raises(ProviderAPIException):
            await provider.generate(request)
