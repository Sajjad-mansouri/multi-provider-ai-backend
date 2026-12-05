from multi_provider_ai_backend.core.exceptions import (
    ResourceConflictException,
    ResourceNotFoundException,
    ServiceUnavailableException,
    StructuredOutputParsingException,
    StructuredOutputValidationException,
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


def test_structured_output_parsing_exception() -> None:
    exc = StructuredOutputParsingException()

    assert exc.status_code == 502
    assert exc.code == "STRUCTURED_OUTPUT_INVALID_JSON"
    assert exc.message == "The AI provider returned invalid JSON."


def test_structured_output_validation_exception() -> None:
    exc = StructuredOutputValidationException()

    assert exc.status_code == 502
    assert exc.code == "STRUCTURED_OUTPUT_SCHEMA_MISMATCH"
    assert exc.message == "The AI provider returned data that does not match the expected schema."
