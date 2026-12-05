import pytest
from pydantic import ValidationError

from multi_provider_ai_backend.schemas.response_format import ResponseFormat


def test_response_format_defaults_to_text() -> None:
    response_format = ResponseFormat()

    assert response_format.type == "text"


def test_response_format_accepts_json() -> None:
    response_format = ResponseFormat(type="json")

    assert response_format.type == "json"


def test_response_format_rejects_unsupported_type() -> None:
    with pytest.raises(ValidationError):
        ResponseFormat(type="xml")


def test_response_format_rejects_extra_fields() -> None:
    with pytest.raises(ValidationError):
        ResponseFormat(type="json", schema_name="candidate")


def test_response_format_is_immutable() -> None:
    response_format = ResponseFormat(type="json")

    with pytest.raises(ValidationError):
        response_format.type = "text"
