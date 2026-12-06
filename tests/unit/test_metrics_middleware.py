import asyncio
from types import SimpleNamespace

import pytest
from prometheus_client import generate_latest
from starlette.types import Message, Receive, Scope

from multi_provider_ai_backend.middleware.metrics import MetricsMiddleware
from multi_provider_ai_backend.observability.metrics import MetricsCollector


def create_scope() -> Scope:
    return {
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


async def empty_receive() -> Message:
    return {
        "type": "http.request",
        "body": b"",
        "more_body": False,
    }


def get_metrics_output(metrics: MetricsCollector) -> str:
    return generate_latest(metrics.registry).decode()


@pytest.mark.asyncio
async def test_metrics_middleware_records_successful_request() -> None:
    metrics = MetricsCollector()
    scope = create_scope()
    scope["route"] = SimpleNamespace(path="/health")

    async def app(scope: Scope, receive: Receive, send) -> None:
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

    middleware = MetricsMiddleware(app, metrics)
    response_messages: list[Message] = []

    async def send(message: Message) -> None:
        response_messages.append(message)

    await middleware(scope, empty_receive, send)

    output = get_metrics_output(metrics)

    assert 'http_requests_total{method="GET",route="/health",status_code="200"} 1.0' in output
    assert "http_request_duration_seconds_count" in output


@pytest.mark.asyncio
async def test_metrics_middleware_records_streaming_duration() -> None:
    metrics = MetricsCollector()
    scope = create_scope()
    scope["route"] = SimpleNamespace(path="/chat/completions/stream")

    async def app(scope: Scope, receive: Receive, send) -> None:
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [],
            }
        )

        await asyncio.sleep(0.02)

        await send(
            {
                "type": "http.response.body",
                "body": b"data",
                "more_body": False,
            }
        )

    middleware = MetricsMiddleware(app, metrics)

    async def send(message: Message) -> None:
        pass

    await middleware(scope, empty_receive, send)

    output = get_metrics_output(metrics)

    assert (
        'http_requests_total{method="GET",route="/chat/completions/stream",status_code="200"} 1.0'
        in output
    )


@pytest.mark.asyncio
async def test_metrics_middleware_records_unmatched_route() -> None:
    metrics = MetricsCollector()
    scope = create_scope()

    async def app(scope: Scope, receive: Receive, send) -> None:
        await send(
            {
                "type": "http.response.start",
                "status": 404,
                "headers": [],
            }
        )
        await send(
            {
                "type": "http.response.body",
                "body": b"Not Found",
            }
        )

    middleware = MetricsMiddleware(app, metrics)

    async def send(message: Message) -> None:
        pass

    await middleware(scope, empty_receive, send)

    output = get_metrics_output(metrics)

    assert 'http_requests_total{method="GET",route="unmatched",status_code="404"} 1.0' in output


@pytest.mark.asyncio
async def test_metrics_middleware_records_server_error() -> None:
    metrics = MetricsCollector()
    scope = create_scope()
    scope["route"] = SimpleNamespace(path="/health")

    async def app(scope: Scope, receive: Receive, send) -> None:
        raise RuntimeError("Unexpected error")

    middleware = MetricsMiddleware(app, metrics)

    async def send(message: Message) -> None:
        pass

    with pytest.raises(RuntimeError, match="Unexpected error"):
        await middleware(scope, empty_receive, send)

    output = get_metrics_output(metrics)

    assert 'http_requests_total{method="GET",route="/health",status_code="500"} 1.0' in output


@pytest.mark.asyncio
async def test_metrics_middleware_ignores_non_http_scope() -> None:
    metrics = MetricsCollector()

    async def app(scope: Scope, receive: Receive, send) -> None:
        return None

    middleware = MetricsMiddleware(app, metrics)

    scope: Scope = {
        "type": "lifespan",
        "asgi": {"version": "3.0"},
    }

    async def send(message: Message) -> None:
        pass

    await middleware(scope, empty_receive, send)

    output = get_metrics_output(metrics)

    assert "http_requests_total{" not in output
    assert "http_request_duration_seconds_count{" not in output
