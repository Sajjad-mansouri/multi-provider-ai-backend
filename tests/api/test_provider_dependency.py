from fastapi.testclient import TestClient

from multi_provider_ai_backend.core.config import Settings
from multi_provider_ai_backend.dependencies.providers import ProviderFactoryDep
from multi_provider_ai_backend.main import create_app


def test_provider_factory_dependency_is_available() -> None:
    settings = Settings(
        gemini_api_key="test-gemini-key",
        coarena_api_key="test-coarena-key",
        _env_file=None,
    )
    app = create_app(settings)

    @app.get("/test/provider-factory")
    async def get_provider_factory_endpoint(
        factory: ProviderFactoryDep,
    ) -> dict[str, object]:
        return {
            "registered_providers": factory.registry.list_providers(),
        }

    with TestClient(app) as client:
        response = client.get("/test/provider-factory")

    assert response.status_code == 200
    assert response.json() == {
        "registered_providers": ["gemini", "coarena"],
    }


def test_provider_factory_builds_both_providers_through_dependency() -> None:
    settings = Settings(
        default_provider="coarena",
        gemini_api_key="test-gemini-key",
        coarena_api_key="test-coarena-key",
        _env_file=None,
    )
    app = create_app(settings)

    @app.get("/test/providers")
    async def get_providers(
        factory: ProviderFactoryDep,
    ) -> dict[str, dict[str, str]]:
        gemini_provider = factory.create("gemini")
        coarena_provider = factory.create("coarena")

        return {
            "gemini": {
                "provider": gemini_provider.provider_name,
                "model": gemini_provider.model,
            },
            "coarena": {
                "provider": coarena_provider.provider_name,
                "model": coarena_provider.model,
            },
        }

    with TestClient(app) as client:
        response = client.get("/test/providers")

    assert response.status_code == 200
    assert response.json() == {
        "gemini": {
            "provider": "gemini",
            "model": settings.gemini_model,
        },
        "coarena": {
            "provider": "coarena",
            "model": settings.coarena_model,
        },
    }
