import logging
from types import SimpleNamespace

import pytest
from starlette.types import Message, Receive, Scope, Send

from multi_provider_ai_backend.middleware.request_logging import (
    RequestLoggingMiddleware,
)


@pytest.mark.asyncio
async def test_request_logging_does_not_expose_sensitive_request_data(
    caplog: pytest.LogCaptureFixture,
) -> None:
    sensitive_path = "secret-user-token"
    sensitive_query = "secret-query-token"
    sensitive_header = "secret-api-key"
    sensitive_body = "secret-prompt-content"

    async def app(
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        await receive()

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

    middleware = RequestLoggingMiddleware(app)

    async def receive() -> Message:
        return {
            "type": "http.request",
            "body": sensitive_body.encode(),
            "more_body": False,
        }

    async def send(message: Message) -> None:
        pass

    scope: Scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "https",
        "path": f"/users/{sensitive_path}",
        "raw_path": f"/users/{sensitive_path}".encode(),
        "query_string": f"token={sensitive_query}".encode(),
        "headers": [
            (b"authorization", f"Bearer {sensitive_header}".encode()),
            (b"content-type", b"application/json"),
        ],
        "server": ("testserver", 443),
        "client": ("127.0.0.1", 12345),
        "state": {"request_id": "req-security-123"},
        "route": SimpleNamespace(path="/users/{user_id}"),
    }

    with caplog.at_level(
        logging.INFO,
        logger="multi_provider_ai_backend.requests",
    ):
        await middleware(scope, receive, send)

    assert len(caplog.records) == 1

    record = caplog.records[0]

    assert record.request_id == "req-security-123"
    assert record.method == "POST"
    assert record.path == "/users/{user_id}"
    assert record.status_code == 200

    for sensitive_value in (
        sensitive_path,
        sensitive_query,
        sensitive_header,
        sensitive_body,
    ):
        assert sensitive_value not in caplog.text
