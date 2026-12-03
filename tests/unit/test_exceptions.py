from multi_provider_ai_backend.core.exceptions import (
    ResourceConflictException,
    ResourceNotFoundException,
    ServiceUnavailableException,
)


def test_resource_not_found_exception() -> None:
    exc = ResourceNotFoundException()

    assert exc.status_code == 404
    assert exc.code == "RESOURCE_NOT_FOUND"
    assert exc.message == "The requested resource was not found."


def test_resource_conflict_exception() -> None:
    exc = ResourceConflictException()

    assert exc.status_code == 409
    assert exc.code == "RESOURCE_CONFLICT"


def test_service_unavailable_exception() -> None:
    exc = ServiceUnavailableException()

    assert exc.status_code == 503
    assert exc.code == "SERVICE_UNAVAILABLE"
