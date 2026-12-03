from fastapi import APIRouter

from multi_provider_ai_backend.dependencies.container import ContainerDep
from multi_provider_ai_backend.schemas.health import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check(
    container: ContainerDep,
) -> HealthResponse:
    settings = container.settings

    return HealthResponse(status="ok", app_name=settings.app_name, version=settings.app_version)
