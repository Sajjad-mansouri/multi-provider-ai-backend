import asyncio

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from multi_provider_ai_backend.dependencies.container import ContainerDep
from multi_provider_ai_backend.schemas.health import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check(
    container: ContainerDep,
) -> HealthResponse:
    settings = container.settings

    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
    )


@router.get("/health/live", tags=["Health"])
async def liveness_check() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/health/ready", tags=["Health"])
async def readiness_check(
    container: ContainerDep,
) -> JSONResponse:
    try:
        async with asyncio.timeout(container.settings.database_health_check_timeout):
            async with container.database_engine.connect() as connection:
                await connection.execute(text("SELECT 1"))

    except (SQLAlchemyError, TimeoutError):
        return JSONResponse(
            status_code=503,
            content={"status": "unavailable"},
        )

    return JSONResponse(
        status_code=200,
        content={"status": "ok"},
    )
