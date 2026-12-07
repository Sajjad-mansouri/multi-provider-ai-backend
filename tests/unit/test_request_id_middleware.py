from uuid import UUID

import pytest
from starlette.types import Message, Receive, Scope, Send

from multi_provider_ai_backend.middleware.request_id import RequestIDMiddleware
from multi_provider_ai_backend.observability.context import get_request_id


@pytest.mark.asyncio
async def test_request_id_middleware_sets_context_and_response_header() -> None:
    captured_request_id: str | None = None
    response_messages: list[Message] = []

    async def app(
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        nonlocal captured_request_id

        captured_request_id = get_request_id()

        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [],
            }
        )

        await send(
            {
                "type": "http.response.body",
                "body": b"OK",
            }
        )

    middleware = RequestIDMiddleware(app)

    async def receive() -> Message:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: Message) -> None:
        response_messages.append(message)

    scope: Scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/health",
        "raw_path": b"/health",
        "query_string": b"",
        "headers": [],
        "server": ("testserver", 80),
        "client": ("127.0.0.1", 12345),
    }

    await middleware(scope, receive, send)

    request_id = scope["state"]["request_id"]

    assert captured_request_id == request_id
    assert get_request_id() is None

    response_start = response_messages[0]
    response_headers = dict(response_start["headers"])

    assert response_headers[b"x-request-id"].decode() == request_id


@pytest.mark.asyncio
async def test_request_id_context_is_reset_when_application_raises() -> None:
    async def app(
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        assert get_request_id() is not None
        raise RuntimeError("Application error")

    middleware = RequestIDMiddleware(app)

    async def receive() -> Message:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: Message) -> None:
        pass

    scope: Scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/health",
        "raw_path": b"/health",
        "query_string": b"",
        "headers": [],
        "server": ("testserver", 80),
        "client": ("127.0.0.1", 12345),
    }

    with pytest.raises(RuntimeError, match="Application error"):
        await middleware(scope, receive, send)

    assert get_request_id() is None


@pytest.mark.asyncio
async def test_request_id_middleware_replaces_existing_response_header() -> None:
    response_messages: list[Message] = []

    async def app(
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [
                    (b"x-request-id", b"untrusted-request-id"),
                    (b"content-type", b"text/plain"),
                ],
            }
        )

        await send(
            {
                "type": "http.response.body",
                "body": b"OK",
            }
        )

    middleware = RequestIDMiddleware(app)

    async def receive() -> Message:
        return {
            "type": "http.request",
            "body": b"",
            "more_body": False,
        }

    async def send(message: Message) -> None:
        response_messages.append(message)

    scope: Scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/health",
        "raw_path": b"/health",
        "query_string": b"",
        "headers": [],
        "server": ("testserver", 80),
        "client": ("127.0.0.1", 12345),
    }

    await middleware(scope, receive, send)

    response_headers = response_messages[0]["headers"]

    request_id_headers = [
        value for name, value in response_headers if name.lower() == b"x-request-id"
    ]

    assert len(request_id_headers) == 1

    request_id = request_id_headers[0].decode()

    assert request_id == scope["state"]["request_id"]
    assert request_id != "untrusted-request-id"
    UUID(request_id)
