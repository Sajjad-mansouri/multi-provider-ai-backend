import json
import logging

from multi_provider_ai_backend.core.logging import JSONFormatter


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
