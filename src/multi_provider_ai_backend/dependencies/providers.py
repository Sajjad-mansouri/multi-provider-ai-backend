from typing import Annotated

from fastapi import Depends

from multi_provider_ai_backend.dependencies.container import ContainerDep
from multi_provider_ai_backend.providers.factory import ProviderFactory


def get_provider_factory(container: ContainerDep) -> ProviderFactory:
    return container.provider_factory


ProviderFactoryDep = Annotated[ProviderFactory, Depends(get_provider_factory)]
