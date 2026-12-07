from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from starlette.middleware.trustedhost import TrustedHostMiddleware

from multi_provider_ai_backend.api.router import api_router
from multi_provider_ai_backend.core.config import Settings, get_settings
from multi_provider_ai_backend.core.exception_handlers import register_exception_handlers
from multi_provider_ai_backend.lifespan import lifespan
from multi_provider_ai_backend.middleware.metrics import MetricsMiddleware
from multi_provider_ai_backend.middleware.request_id import RequestIDMiddleware
from multi_provider_ai_backend.middleware.request_logging import RequestLoggingMiddleware
from multi_provider_ai_backend.middleware.timing import TimingMiddleware
from multi_provider_ai_backend.observability.metrics import MetricsCollector
from multi_provider_ai_backend.observability.tracing import TracingManager


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved_settings = settings or get_settings()

    app = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        debug=resolved_settings.debug,
        lifespan=lifespan,
    )

    metrics = MetricsCollector()

    tracing = TracingManager(
        service_name=resolved_settings.tracing_service_name,
    )

    app.state.settings = resolved_settings
    app.state.metrics = metrics
    app.state.tracing = tracing

    app.include_router(api_router)
    register_exception_handlers(app)
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=resolved_settings.trusted_hosts,
    )

    if resolved_settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=resolved_settings.cors_origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
    app.add_middleware(
        MetricsMiddleware,
        metrics=metrics,
    )
    app.add_middleware(RequestLoggingMiddleware)
    app.add_middleware(TimingMiddleware)
    app.add_middleware(RequestIDMiddleware)

    FastAPIInstrumentor.instrument_app(
        app,
        tracer_provider=tracing.provider,
    )

    return app


app = create_app()
