from fastapi import APIRouter

from multi_provider_ai_backend.api.routes import health

api_router = APIRouter()

api_router.include_router(health.router)
