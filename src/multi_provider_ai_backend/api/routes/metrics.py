from fastapi import APIRouter, Request
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

router = APIRouter(tags=["Metrics"])


@router.get(
    "/metrics",
    include_in_schema=False,
)
async def get_metrics(request: Request) -> Response:
    metrics = request.app.state.metrics

    return Response(
        content=generate_latest(metrics.registry),
        media_type=CONTENT_TYPE_LATEST,
    )
