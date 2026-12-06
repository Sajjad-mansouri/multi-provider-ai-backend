from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from multi_provider_ai_backend.observability.tracing import TracingManager


def test_tracing_manager_creates_tracer() -> None:
    manager = TracingManager(
        service_name="test-ai-backend",
    )

    tracer = manager.get_tracer("test.instrumentation")

    assert tracer is not None

    manager.shutdown()


def test_tracing_manager_records_finished_spans() -> None:
    exporter = InMemorySpanExporter()
    processor = SimpleSpanProcessor(exporter)

    manager = TracingManager(
        service_name="test-ai-backend",
        span_processor=processor,
    )

    tracer = manager.get_tracer("test.instrumentation")

    with tracer.start_as_current_span("test-operation"):
        pass

    finished_spans = exporter.get_finished_spans()

    assert len(finished_spans) == 1

    span = finished_spans[0]

    assert span.name == "test-operation"
    assert span.resource.attributes["service.name"] == "test-ai-backend"

    manager.shutdown()


def test_tracing_manager_force_flush() -> None:
    exporter = InMemorySpanExporter()
    processor = SimpleSpanProcessor(exporter)

    manager = TracingManager(
        service_name="test-ai-backend",
        span_processor=processor,
    )

    tracer = manager.get_tracer("test.instrumentation")

    with tracer.start_as_current_span("flush-operation"):
        pass

    assert manager.force_flush() is True
    assert len(exporter.get_finished_spans()) == 1

    manager.shutdown()
