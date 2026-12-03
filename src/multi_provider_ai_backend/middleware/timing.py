from time import perf_counter

from starlette.types import ASGIApp, Message, Receive, Scope, Send


class TimingMiddleware:
    def __init__(self, app: ASGIApp, header_name: str = "X-Process-Time"):
        self.app = app
        self.header_name = header_name

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:

        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        start_time = perf_counter()

        async def send_with_timing(message: Message) -> None:
            if message["type"] == "http.response.start":
                elapsed_time = perf_counter() - start_time

                headers = list(message.get("headers", []))
                headers.append(
                    (
                        self.header_name.lower().encode("latin-1"),
                        f"{elapsed_time:.6f}".encode("latin-1"),
                    )
                )
                message["headers"] = headers

            await send(message)

        await self.app(scope, receive, send_with_timing)
