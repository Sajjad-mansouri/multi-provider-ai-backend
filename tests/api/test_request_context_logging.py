import io
import json
import logging

from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient

from multi_provider_ai_backend.core.logging import (
    JSONFormatter,
    RequestContextFilter,
    configure_logging,
)
from multi_provider_ai_backend.middleware.request_id import RequestIDMiddleware
from multi_provider_ai_backend.observability.tracing import TracingManager


def test_request_id_is_added_automatically_to_application_logs() -> None:
    configure_logging("INFO")

    log_stream = io.StringIO()

    capture_handler = logging.StreamHandler(log_stream)
    capture_handler.setFormatter(JSONFormatter())
    capture_handler.addFilter(RequestContextFilter())

    root_logger = logging.getLogger()
    root_logger.addHandler(capture_handler)

    try:
        app = FastAPI()
        router = APIRouter()

        test_logger = logging.getLogger("test.application")

        @router.get("/test")
        async def test_endpoint() -> dict[str, str]:
            test_logger.info("Application log without explicit request ID")
            return {"status": "ok"}

        app.include_router(router)
        app.add_middleware(RequestIDMiddleware)

        with TestClient(app) as client:
            response = client.get("/test")

        assert response.status_code == 200

        request_id = response.headers["x-request-id"]

        log_entries = [
            json.loads(line) for line in log_stream.getvalue().splitlines() if line.strip()
        ]

        application_logs = [entry for entry in log_entries if entry["logger"] == "test.application"]

        assert len(application_logs) == 1

        application_log = application_logs[0]

        assert application_log["message"] == ("Application log without explicit request ID")
        assert application_log["request_id"] == request_id

    finally:
        root_logger.removeHandler(capture_handler)
        capture_handler.close()


def test_request_context_is_cleared_after_request() -> None:
    configure_logging("INFO")

    log_stream = io.StringIO()

    capture_handler = logging.StreamHandler(log_stream)
    capture_handler.setFormatter(JSONFormatter())
    capture_handler.addFilter(RequestContextFilter())

    root_logger = logging.getLogger()
    root_logger.addHandler(capture_handler)

    try:
        app = FastAPI()
        router = APIRouter()

        test_logger = logging.getLogger("test.application")

        @router.get("/test")
        async def test_endpoint() -> dict[str, str]:
            test_logger.info("Request log")
            return {"status": "ok"}

        app.include_router(router)
        app.add_middleware(RequestIDMiddleware)

        with TestClient(app) as client:
            response = client.get("/test")
            assert response.status_code == 200

        test_logger.info("Log outside request context")

        log_entries = [
            json.loads(line) for line in log_stream.getvalue().splitlines() if line.strip()
        ]

        application_logs = [entry for entry in log_entries if entry["logger"] == "test.application"]

        assert len(application_logs) == 2

        assert application_logs[0]["request_id"] == (response.headers["x-request-id"])
        assert application_logs[1]["request_id"] is None

    finally:
        root_logger.removeHandler(capture_handler)
        capture_handler.close()


def test_trace_and_span_ids_are_added_to_application_logs() -> None:
    configure_logging("INFO")

    log_stream = io.StringIO()

    capture_handler = logging.StreamHandler(log_stream)
    capture_handler.setFormatter(JSONFormatter())
    capture_handler.addFilter(RequestContextFilter())

    root_logger = logging.getLogger()
    root_logger.addHandler(capture_handler)

    tracing = TracingManager(
        service_name="test-service",
    )

    expected_context: dict[str, str] = {}

    try:
        app = FastAPI()
        router = APIRouter()

        test_logger = logging.getLogger("test.application")
        tracer = tracing.get_tracer("test.application")

        @router.get("/test")
        async def test_endpoint() -> dict[str, str]:
            with tracer.start_as_current_span("test-request") as span:
                span_context = span.get_span_context()

                expected_context["trace_id"] = f"{span_context.trace_id:032x}"
                expected_context["span_id"] = f"{span_context.span_id:016x}"

                test_logger.info("Application log inside active span")

            return {"status": "ok"}

        app.include_router(router)
        app.add_middleware(RequestIDMiddleware)

        with TestClient(app) as client:
            response = client.get("/test")

        assert response.status_code == 200

        log_entries = [
            json.loads(line) for line in log_stream.getvalue().splitlines() if line.strip()
        ]

        application_logs = [entry for entry in log_entries if entry["logger"] == "test.application"]

        assert len(application_logs) == 1

        application_log = application_logs[0]

        assert application_log["message"] == ("Application log inside active span")
        assert application_log["request_id"] == response.headers["x-request-id"]
        assert application_log["trace_id"] == expected_context["trace_id"]
        assert application_log["span_id"] == expected_context["span_id"]

    finally:
        root_logger.removeHandler(capture_handler)
        capture_handler.close()
        tracing.shutdown()
