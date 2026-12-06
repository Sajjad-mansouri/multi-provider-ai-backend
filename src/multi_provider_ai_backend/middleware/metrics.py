from time import perf_counter

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from multi_provider_ai_backend.observability.metrics import MetricsCollector


class MetricsMiddleware:
    def __init__(
        self,
        app: ASGIApp,
        metrics: MetricsCollector,
    ) -> None:
        self.app = app
        self.metrics = metrics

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
        status_code = 500
        start_time = perf_counter()

        async def send_with_metrics(message: Message) -> None:
            nonlocal status_code

            if message["type"] == "http.response.start":
                status_code = message["status"]

            await send(message)

        try:
            await self.app(scope, receive, send_with_metrics)
        finally:
            elapsed_time = perf_counter() - start_time

            route = scope.get("route")
            route_path = getattr(route, "path", "unmatched")

            self.metrics.observe_http_request(
                method=method,
                route=route_path,
                status_code=status_code,
                duration=elapsed_time,
            )
