from collections.abc import AsyncIterator
from decimal import Decimal
from types import SimpleNamespace
from uuid import UUID

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from multi_provider_ai_backend.core.config import Settings
from multi_provider_ai_backend.db.session import get_database_session
from multi_provider_ai_backend.dependencies.chat import get_chat_service
from multi_provider_ai_backend.main import create_app
from multi_provider_ai_backend.providers.models import TokenUsage
from multi_provider_ai_backend.repositories.usage import UsageRepository
from multi_provider_ai_backend.schemas.chat import ChatCompletionInput


class FakeChatServiceWithUsage:
    async def complete(
        self,
        request: ChatCompletionInput,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            content="Integration test response",
            provider="coarena",
            model="coarena-test-model",
            usage=TokenUsage(
                input_tokens=100,
                output_tokens=50,
                total_tokens=150,
            ),
            estimated_cost=Decimal("0.0003"),
        )


@pytest.mark.asyncio
async def test_chat_api_persists_usage_in_postgresql(
    db_session: AsyncSession,
) -> None:
    app = create_app(Settings(_env_file=None))

    async def override_database_session() -> AsyncIterator[AsyncSession]:
        yield db_session

    app.dependency_overrides[get_chat_service] = lambda: FakeChatServiceWithUsage()
    app.dependency_overrides[get_database_session] = override_database_session

    transport = ASGITransport(app=app)

    async with AsyncClient(
        transport=transport,
        base_url="http://testserver",
    ) as client:
        response = await client.post(
            "/chat/completions",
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

    response_data = response.json()

    assert response_data["content"] == "Integration test response"
    assert response_data["provider"] == "coarena"
    assert response_data["model"] == "coarena-test-model"
    assert response_data["usage"]["input_tokens"] == 100
    assert response_data["usage"]["output_tokens"] == 50
    assert response_data["usage"]["total_tokens"] == 150
    assert response_data["estimated_cost"] == "0.0003"

    request_id = response.headers["x-request-id"]
    assert request_id

    repository = UsageRepository(db_session)

    record = await repository.get_by_request_id(request_id)

    assert record is not None
    assert record.request_id == request_id
    assert record.provider == "coarena"
    assert record.model == "coarena-test-model"
    assert record.input_tokens == 100
    assert record.output_tokens == 50
    assert record.total_tokens == 150
    assert record.cached_input_tokens is None
    assert record.estimated_cost == Decimal("0.00030000")
    assert record.status == "succeeded"


@pytest.mark.asyncio
async def test_chat_api_succeeds_when_usage_persistence_fails(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request_id = "00000000-0000-0000-0000-000000000001"

    repository = UsageRepository(db_session)

    existing_record = await repository.create(
        request_id=request_id,
        provider="existing-provider",
        model="existing-model",
        input_tokens=10,
        output_tokens=5,
        total_tokens=15,
        cached_input_tokens=None,
        estimated_cost=Decimal("0.0001"),
        status="succeeded",
    )

    await db_session.commit()

    monkeypatch.setattr(
        "multi_provider_ai_backend.middleware.request_id.uuid4",
        lambda: UUID(request_id),
    )

    app = create_app(Settings(_env_file=None))

    async def override_database_session() -> AsyncIterator[AsyncSession]:
        yield db_session

    app.dependency_overrides[get_chat_service] = lambda: FakeChatServiceWithUsage()
    app.dependency_overrides[get_database_session] = override_database_session

    transport = ASGITransport(app=app)

    async with AsyncClient(
        transport=transport,
        base_url="http://testserver",
    ) as client:
        response = await client.post(
            "/chat/completions",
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

    response_data = response.json()

    assert response_data["content"] == "Integration test response"
    assert response_data["provider"] == "coarena"
    assert response_data["usage"]["total_tokens"] == 150

    assert response.headers["x-request-id"] == request_id

    persisted_record = await repository.get_by_request_id(request_id)

    assert persisted_record is not None
    assert persisted_record.id == existing_record.id
    assert persisted_record.provider == "existing-provider"
    assert persisted_record.model == "existing-model"
    assert persisted_record.input_tokens == 10
    assert persisted_record.output_tokens == 5
    assert persisted_record.total_tokens == 15
    assert persisted_record.estimated_cost == Decimal("0.00010000")
