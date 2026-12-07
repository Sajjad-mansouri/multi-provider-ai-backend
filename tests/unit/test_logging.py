import io
import json
import logging
from datetime import UTC, datetime

from opentelemetry import trace
from opentelemetry.trace import NonRecordingSpan, SpanContext, TraceFlags

from multi_provider_ai_backend.core.logging import (
    ApplicationStreamHandler,
    JSONFormatter,
    RequestContextFilter,
    configure_logging,
)
from multi_provider_ai_backend.observability.context import (
    reset_request_id,
    set_request_id,
)


def test_json_formatter_includes_standard_fields() -> None:
    formatter = JSONFormatter()

    record = logging.LogRecord(
        name="test.logger",
        level=logging.INFO,
        pathname=__file__,
        lineno=10,
        msg="Test message",
        args=(),
        exc_info=None,
    )

    result = json.loads(formatter.format(record))

    assert result["level"] == "INFO"
    assert result["logger"] == "test.logger"
    assert result["message"] == "Test message"
    assert "timestamp" in result


def test_json_formatter_includes_extra_fields() -> None:
    formatter = JSONFormatter()

    record = logging.LogRecord(
        name="test.logger",
        level=logging.INFO,
        pathname=__file__,
        lineno=10,
        msg="Request completed",
        args=(),
        exc_info=None,
    )

    record.request_id = "test-request-id"
    record.status_code = 200

    result = json.loads(formatter.format(record))

    assert result["request_id"] == "test-request-id"
    assert result["status_code"] == 200


def test_json_formatter_uses_log_record_timestamp() -> None:
    formatter = JSONFormatter()

    record = logging.LogRecord(
        name="test.logger",
        level=logging.INFO,
        pathname=__file__,
        lineno=10,
        msg="Test message",
        args=(),
        exc_info=None,
    )

    result = json.loads(formatter.format(record))

    expected_timestamp = datetime.fromtimestamp(
        record.created,
        tz=UTC,
    ).isoformat()

    assert result["timestamp"] == expected_timestamp


def test_json_formatter_protects_reserved_fields() -> None:
    formatter = JSONFormatter()

    record = logging.LogRecord(
        name="test.logger",
        level=logging.INFO,
        pathname=__file__,
        lineno=10,
        msg="Original message",
        args=(),
        exc_info=None,
    )

    record.level = "DEBUG"
    record.logger = "fake.logger"
    record.message = "Fake message"
    record.timestamp = "fake-timestamp"

    result = json.loads(formatter.format(record))

    assert result["level"] == "INFO"
    assert result["logger"] == "test.logger"
    assert result["message"] == "Original message"
    assert result["timestamp"] != "fake-timestamp"


def test_request_context_filter_adds_request_id() -> None:
    request_id = "request-context-123"
    token = set_request_id(request_id)

    try:
        record = logging.LogRecord(
            name="test.logger",
            level=logging.INFO,
            pathname=__file__,
            lineno=10,
            msg="Test message",
            args=(),
            exc_info=None,
        )

        log_filter = RequestContextFilter()

        assert log_filter.filter(record) is True
        assert record.request_id == request_id
    finally:
        reset_request_id(token)


def test_request_context_filter_preserves_existing_request_id() -> None:
    token = set_request_id("context-request-id")

    try:
        record = logging.LogRecord(
            name="test.logger",
            level=logging.INFO,
            pathname=__file__,
            lineno=10,
            msg="Test message",
            args=(),
            exc_info=None,
        )

        record.request_id = "explicit-request-id"

        log_filter = RequestContextFilter()

        assert log_filter.filter(record) is True
        assert record.request_id == "explicit-request-id"
    finally:
        reset_request_id(token)


def test_request_context_filter_adds_trace_and_span_ids() -> None:
    span_context = SpanContext(
        trace_id=0x1234567890ABCDEF1234567890ABCDEF,
        span_id=0x1234567890ABCDEF,
        is_remote=False,
        trace_flags=TraceFlags(TraceFlags.SAMPLED),
    )

    span = NonRecordingSpan(span_context)

    record = logging.LogRecord(
        name="test.logger",
        level=logging.INFO,
        pathname=__file__,
        lineno=10,
        msg="Test message",
        args=(),
        exc_info=None,
    )

    with trace.use_span(span):
        log_filter = RequestContextFilter()
        assert log_filter.filter(record) is True

    assert record.trace_id == "1234567890abcdef1234567890abcdef"
    assert record.span_id == "1234567890abcdef"


def test_request_context_filter_uses_none_without_active_span() -> None:
    record = logging.LogRecord(
        name="test.logger",
        level=logging.INFO,
        pathname=__file__,
        lineno=10,
        msg="Test message",
        args=(),
        exc_info=None,
    )

    log_filter = RequestContextFilter()

    assert log_filter.filter(record) is True
    assert record.trace_id is None
    assert record.span_id is None


def test_configure_logging_preserves_existing_handlers() -> None:
    root_logger = logging.getLogger()
    original_level = root_logger.level

    existing_handler = logging.StreamHandler(io.StringIO())
    root_logger.addHandler(existing_handler)

    try:
        configure_logging("DEBUG")

        assert existing_handler in root_logger.handlers
        assert root_logger.level == logging.DEBUG

    finally:
        root_logger.removeHandler(existing_handler)
        existing_handler.close()

        for handler in root_logger.handlers[:]:
            if isinstance(handler, ApplicationStreamHandler):
                root_logger.removeHandler(handler)
                handler.close()

        root_logger.setLevel(original_level)


def test_configure_logging_does_not_create_duplicate_handlers() -> None:
    root_logger = logging.getLogger()
    original_level = root_logger.level

    try:
        configure_logging("INFO")
        configure_logging("DEBUG")

        application_handlers = [
            handler
            for handler in root_logger.handlers
            if isinstance(handler, ApplicationStreamHandler)
        ]

        assert len(application_handlers) == 1
        assert root_logger.level == logging.DEBUG

    finally:
        for handler in root_logger.handlers[:]:
            if isinstance(handler, ApplicationStreamHandler):
                root_logger.removeHandler(handler)
                handler.close()

        root_logger.setLevel(original_level)
