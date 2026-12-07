import logging

from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger("multi_provider_ai_backend.requests")


class RequestLoggingMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        method = scope["method"]

        async def send_with_logging(message: Message) -> None:
            if message["type"] == "http.response.start":
                request_id = scope.get("state", {}).get("request_id")

                route = scope.get("route")
                route_path = getattr(route, "path", "<unmatched>")

                logger.info(
                    "HTTP request completed",
                    extra={
                        "request_id": request_id,
                        "method": method,
                        "path": route_path,
                        "status_code": message["status"],
                    },
                )

            await send(message)

        await self.app(scope, receive, send_with_logging)
