from collections.abc import AsyncIterator
from decimal import Decimal

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from multi_provider_ai_backend.core.config import Settings
from multi_provider_ai_backend.db.session import get_database_session
from multi_provider_ai_backend.dependencies.streaming import get_streaming_service
from multi_provider_ai_backend.main import create_app
from multi_provider_ai_backend.providers.models import (
    ChatCompletionStreamChunk,
    TokenUsage,
)
from multi_provider_ai_backend.repositories.usage import UsageRepository
from multi_provider_ai_backend.schemas.chat import (
    ChatCompletionInput,
    ChatCompletionStreamUsageOutput,
)


class FakeStreamingService:
    def __init__(self) -> None:
        self.closed = False

    async def stream(
        self,
        request: ChatCompletionInput,
    ) -> AsyncIterator[ChatCompletionStreamChunk | ChatCompletionStreamUsageOutput]:
        try:
            yield ChatCompletionStreamChunk(
                content="Integration",
                provider="coarena",
                model="coarena-stream-model",
            )

            yield ChatCompletionStreamChunk(
                content=" test",
                provider="coarena",
                model="coarena-stream-model",
            )

            yield ChatCompletionStreamUsageOutput(
                provider="coarena",
                model="coarena-stream-model",
                usage=TokenUsage(
                    input_tokens=120,
                    output_tokens=60,
                    total_tokens=180,
                ),
                estimated_cost=Decimal("0.0004"),
            )
        finally:
            self.closed = True


@pytest.mark.asyncio
async def test_streaming_api_persists_usage_in_postgresql(
    db_session: AsyncSession,
) -> None:
    app = create_app(Settings(_env_file=None))

    streaming_service = FakeStreamingService()

    async def override_database_session() -> AsyncIterator[AsyncSession]:
        yield db_session

    app.dependency_overrides[get_streaming_service] = lambda: streaming_service
    app.dependency_overrides[get_database_session] = override_database_session

    transport = ASGITransport(app=app)

    async with AsyncClient(
        transport=transport,
        base_url="http://testserver",
    ) as client:
        response = await client.post(
            "/chat/completions/stream",
            json={
                "messages": [
                    {
                        "role": "user",
                        "content": "Hello",
                    }
                ],
                "provider": "coarena",
            },
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")

    assert "event: chunk" in response.text
    assert "event: usage" in response.text
    assert "event: done" in response.text

    assert (
        response.text.index("event: chunk")
        < response.text.index("event: usage")
        < response.text.index("event: done")
    )

    assert streaming_service.closed is True

    request_id = response.headers["x-request-id"]
    assert request_id

    repository = UsageRepository(db_session)

    record = await repository.get_by_request_id(request_id)

    assert record is not None
    assert record.request_id == request_id
    assert record.provider == "coarena"
    assert record.model == "coarena-stream-model"
    assert record.input_tokens == 120
    assert record.output_tokens == 60
    assert record.total_tokens == 180
    assert record.cached_input_tokens is None
    assert record.estimated_cost == Decimal("0.00040000")
    assert record.status == "succeeded"
