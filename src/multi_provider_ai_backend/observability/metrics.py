from prometheus_client import CollectorRegistry, Counter, Histogram


class MetricsCollector:
    def __init__(
        self,
        registry: CollectorRegistry | None = None,
    ) -> None:
        self.registry = registry or CollectorRegistry()

        self.http_requests_total = Counter(
            name="http_requests",
            documentation="Total number of HTTP requests.",
            labelnames=("method", "route", "status_code"),
            registry=self.registry,
        )

        self.http_request_duration_seconds = Histogram(
            name="http_request_duration_seconds",
            documentation="HTTP request processing duration in seconds.",
            labelnames=("method", "route"),
            registry=self.registry,
        )

        self.provider_requests_total = Counter(
            name="provider_requests",
            documentation="Total number of provider requests.",
            labelnames=("provider", "model", "status"),
            registry=self.registry,
        )

        self.provider_request_duration_seconds = Histogram(
            name="provider_request_duration_seconds",
            documentation="Provider request duration in seconds.",
            labelnames=("provider", "model"),
            registry=self.registry,
        )

    def observe_http_request(
        self,
        method: str,
        route: str,
        status_code: int,
        duration: float,
    ) -> None:
        self.http_requests_total.labels(
            method=method,
            route=route,
            status_code=str(status_code),
        ).inc()

        self.http_request_duration_seconds.labels(
            method=method,
            route=route,
        ).observe(duration)

    def observe_provider_request(
        self,
        provider: str,
        model: str,
        status: str,
        duration: float,
    ) -> None:
        self.provider_requests_total.labels(
            provider=provider,
            model=model,
            status=status,
        ).inc()

        self.provider_request_duration_seconds.labels(
            provider=provider,
            model=model,
        ).observe(duration)
