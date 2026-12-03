from fastapi import FastAPI

from multi_provider_ai_backend.api.router import api_router
from multi_provider_ai_backend.core.config import Settings, get_settings
from multi_provider_ai_backend.lifespan import lifespan


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved_settings = settings or get_settings()

    app = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        debug=resolved_settings.debug,
        lifespan=lifespan,
    )
    app.state.settings = resolved_settings
    app.include_router(api_router)
    return app


app = create_app()
