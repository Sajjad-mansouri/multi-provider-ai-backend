import json

import httpx
import pytest

from multi_provider_ai_backend.core.exceptions import (
    ProviderAPIException,
    ServiceUnavailableException,
)
from multi_provider_ai_backend.providers.gemini.adapter import GeminiProvider
from multi_provider_ai_backend.providers.models import (
    ChatCompletionRequest,
    ChatMessage,
)


@pytest.mark.asyncio
async def test_gemini_provider_sends_correct_request() -> None:
    captured_request: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_request["url"] = str(request.url)
        captured_request["headers"] = dict(request.headers)
        captured_request["body"] = json.loads(request.content)

        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "Hello "},
                                {"text": "from Gemini"},
                            ]
                        }
                    }
                ]
            },
        )

    transport = httpx.MockTransport(handler)

    async with httpx.AsyncClient(transport=transport) as client:
        provider = GeminiProvider(
            api_key="test-gemini-key",
            model="test-gemini-model",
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

    assert result.content == "Hello from Gemini"
    assert result.provider == "gemini"
    assert result.model == "test-gemini-model"

    assert captured_request["url"] == (
        "https://generativelanguage.googleapis.com/v1beta/models/test-gemini-model:generateContent"
    )

    headers = captured_request["headers"]
    assert isinstance(headers, dict)
    assert headers["x-goog-api-key"] == "test-gemini-key"

    body = captured_request["body"]
    assert isinstance(body, dict)
    assert body["systemInstruction"] == {"parts": [{"text": "Be concise."}]}
    assert body["contents"] == [
        {
            "role": "user",
            "parts": [{"text": "Hello"}],
        }
    ]
    assert body["generationConfig"] == {
        "temperature": 0.5,
        "maxOutputTokens": 100,
    }


@pytest.mark.asyncio
async def test_gemini_provider_rejects_missing_api_key() -> None:
    async with httpx.AsyncClient() as client:
        with pytest.raises(ServiceUnavailableException):
            GeminiProvider(
                api_key=None,
                model="test-model",
                http_client=client,
            )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "expected_retryable"),
    [
        (401, False),
        (429, True),
        (503, True),
    ],
)
async def test_gemini_provider_classifies_http_errors(
    status_code: int,
    expected_retryable: bool,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code,
            json={"error": {"message": "Gemini API error"}},
        )

    transport = httpx.MockTransport(handler)

    async with httpx.AsyncClient(transport=transport) as client:
        provider = GeminiProvider(
            api_key="test-key",
            model="test-model",
            http_client=client,
        )

        request = ChatCompletionRequest(
            messages=(ChatMessage(role="user", content="Hello"),),
        )

        with pytest.raises(ProviderAPIException) as exc_info:
            await provider.generate(request)

    exception = exc_info.value

    assert exception.status_code == 502
    assert exception.provider_status_code == status_code
    assert exception.retryable is expected_retryable
    assert exception.provider == "gemini"


@pytest.mark.asyncio
async def test_gemini_provider_classifies_timeout_as_retryable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Request timed out")

    transport = httpx.MockTransport(handler)

    async with httpx.AsyncClient(transport=transport) as client:
        provider = GeminiProvider(
            api_key="test-key",
            model="test-model",
            http_client=client,
        )

        request = ChatCompletionRequest(
            messages=(ChatMessage(role="user", content="Hello"),),
        )

        with pytest.raises(ProviderAPIException) as exc_info:
            await provider.generate(request)

    exception = exc_info.value

    assert exception.provider == "gemini"
    assert exception.provider_status_code is None
    assert exception.retryable is True


@pytest.mark.asyncio
async def test_gemini_provider_classifies_invalid_json_as_non_retryable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=b"invalid-json",
        )

    transport = httpx.MockTransport(handler)

    async with httpx.AsyncClient(transport=transport) as client:
        provider = GeminiProvider(
            api_key="test-key",
            model="test-model",
            http_client=client,
        )

        request = ChatCompletionRequest(
            messages=(ChatMessage(role="user", content="Hello"),),
        )

        with pytest.raises(ProviderAPIException) as exc_info:
            await provider.generate(request)

    exception = exc_info.value

    assert exception.provider == "gemini"
    assert exception.retryable is False


@pytest.mark.asyncio
async def test_gemini_provider_handles_unexpected_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"unexpected": "response"},
        )

    transport = httpx.MockTransport(handler)

    async with httpx.AsyncClient(transport=transport) as client:
        provider = GeminiProvider(
            api_key="test-key",
            model="test-model",
            http_client=client,
        )

        request = ChatCompletionRequest(
            messages=(ChatMessage(role="user", content="Hello"),),
        )

        with pytest.raises(ProviderAPIException) as exc_info:
            await provider.generate(request)

    assert exc_info.value.retryable is False
