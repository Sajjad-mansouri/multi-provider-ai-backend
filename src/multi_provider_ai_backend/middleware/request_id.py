from uuid import uuid4

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from multi_provider_ai_backend.observability.context import (
    reset_request_id,
    set_request_id,
)


class RequestIDMiddleware:
    def __init__(
        self,
        app: ASGIApp,
        header_name: str = "X-Request-ID",
    ) -> None:
        self.app = app
        self.header_name = header_name

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = str(uuid4())

        scope.setdefault("state", {})
        scope["state"]["request_id"] = request_id

        token = set_request_id(request_id)

        async def send_with_request_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                header_name = self.header_name.lower().encode("latin-1")
                headers = [
                    (name, value)
                    for name, value in message.get("headers", [])
                    if name.lower() != header_name
                ]

                headers.append((header_name, request_id.encode("latin-1")))
                message["headers"] = headers

            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            reset_request_id(token)
