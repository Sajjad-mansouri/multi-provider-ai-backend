import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from multi_provider_ai_backend.core.container import ApplicationContainer
from multi_provider_ai_backend.core.logging import configure_logging

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = app.state.settings
    configure_logging(settings.log_level)
    container = ApplicationContainer(settings=app.state.settings)
    app.state.container = container

    logger.info("Application startup completed", extra={"app_name": settings.app_name})

    try:
        yield

    finally:
        logger.info("Application shutdown started")
        del app.state.container
