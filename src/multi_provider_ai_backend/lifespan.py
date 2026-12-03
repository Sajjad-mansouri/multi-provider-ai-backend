from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from multi_provider_ai_backend.core.container import ApplicationContainer


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    container = ApplicationContainer(settings=app.state.settings)
    app.state.container = container

    try:
        yield

    finally:
        del app.state.container
