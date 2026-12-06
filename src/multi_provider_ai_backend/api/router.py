from fastapi import APIRouter

from multi_provider_ai_backend.api.routes import chat, health, metrics

api_router = APIRouter()

api_router.include_router(health.router)
api_router.include_router(chat.router)
api_router.include_router(metrics.router)
