from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.trace import Tracer


class TracingManager:
    def __init__(
        self,
        service_name: str,
        span_processor: SpanProcessor | None = None,
    ) -> None:
        self.provider = TracerProvider(
            resource=Resource.create(
                {
                    "service.name": service_name,
                }
            )
        )

        if span_processor is not None:
            self.provider.add_span_processor(span_processor)

    def get_tracer(
        self,
        instrumentation_name: str,
    ) -> Tracer:
        return self.provider.get_tracer(instrumentation_name)

    def force_flush(
        self,
        timeout_millis: int = 30000,
    ) -> bool:
        return self.provider.force_flush(
            timeout_millis=timeout_millis,
        )

    def shutdown(self) -> None:
        self.provider.shutdown()
