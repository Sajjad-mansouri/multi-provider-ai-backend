import json
import logging
from datetime import UTC, datetime
from typing import Any

from opentelemetry import trace

from multi_provider_ai_backend.observability.context import get_request_id

STANDARD_LOG_RECORD_FIELDS = {
    "args",
    "asctime",
    "created",
    "exc_info",
    "exc_text",
    "filename",
    "funcName",
    "levelname",
    "levelno",
    "lineno",
    "module",
    "msecs",
    "message",
    "msg",
    "name",
    "pathname",
    "process",
    "processName",
    "relativeCreated",
    "stack_info",
    "thread",
    "threadName",
    "taskName",
}

RESERVED_LOG_FIELDS = {
    "timestamp",
    "level",
    "logger",
    "message",
    "exception",
}


class RequestContextFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "request_id"):
            record.request_id = get_request_id()

        span_context = trace.get_current_span().get_span_context()

        if not hasattr(record, "trace_id"):
            record.trace_id = f"{span_context.trace_id:032x}" if span_context.is_valid else None

        if not hasattr(record, "span_id"):
            record.span_id = f"{span_context.span_id:016x}" if span_context.is_valid else None

        return True


class JSONFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        timestamp = datetime.fromtimestamp(
            record.created,
            tz=UTC,
        ).isoformat()

        log_data: dict[str, Any] = {
            "timestamp": timestamp,
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)

        extra_fields = {
            key: value
            for key, value in record.__dict__.items()
            if key not in STANDARD_LOG_RECORD_FIELDS and key not in RESERVED_LOG_FIELDS
        }

        log_data.update(extra_fields)

        return json.dumps(
            log_data,
            ensure_ascii=False,
            default=str,
        )


class ApplicationStreamHandler(logging.StreamHandler):
    """Stream handler managed by the application logging configuration."""


def configure_logging(log_level: str = "INFO") -> None:
    root_logger = logging.getLogger()

    for handler in root_logger.handlers[:]:
        if isinstance(handler, ApplicationStreamHandler):
            root_logger.removeHandler(handler)
            handler.close()

    application_handler = ApplicationStreamHandler()
    application_handler.setFormatter(JSONFormatter())
    application_handler.addFilter(RequestContextFilter())

    root_logger.addHandler(application_handler)
    root_logger.setLevel(log_level.upper())
