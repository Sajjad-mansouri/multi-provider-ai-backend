import pytest
from pydantic import BaseModel, ValidationError

from multi_provider_ai_backend.core.exceptions import (
    StructuredOutputParsingException,
    StructuredOutputValidationException,
)
from multi_provider_ai_backend.services.structured_output import JSONOutputParser


class CandidateOutput(BaseModel):
    name: str
    experience_years: int
    skills: list[str]


@pytest.fixture
def parser() -> JSONOutputParser:
    return JSONOutputParser()


def test_parse_valid_json_object(parser: JSONOutputParser) -> None:
    raw_content = '{"name": "John Smith", "experience_years": 5}'

    result = parser.parse_object(raw_content)

    assert result["name"] == "John Smith"
    assert result["experience_years"] == 5


def test_parse_nested_json_object(parser: JSONOutputParser) -> None:
    raw_content = """
    {
        "personal_info": {
            "name": "John Smith"
        },
        "skills": ["Python", "Django"]
    }
    """

    result = parser.parse_object(raw_content)

    assert result["personal_info"]["name"] == "John Smith"
    assert result["skills"] == ["Python", "Django"]


def test_parse_invalid_json(parser: JSONOutputParser) -> None:
    raw_content = '{"name": "John Smith", "age": }'

    with pytest.raises(StructuredOutputParsingException):
        parser.parse_object(raw_content)


@pytest.mark.parametrize(
    "raw_content",
    [
        "[]",
        '"hello"',
        "123",
        "true",
        "null",
    ],
)
def test_parse_rejects_non_object_json(
    parser: JSONOutputParser,
    raw_content: str,
) -> None:
    with pytest.raises(StructuredOutputParsingException):
        parser.parse_object(raw_content)


def test_parse_and_validate_valid_data(parser: JSONOutputParser) -> None:
    raw_content = """
    {
        "name": "John Smith",
        "experience_years": 5,
        "skills": ["Python", "Django"]
    }
    """

    result = parser.parse_and_validate(
        raw_content=raw_content,
        output_schema=CandidateOutput,
    )

    assert isinstance(result, CandidateOutput)
    assert result.name == "John Smith"
    assert result.experience_years == 5
    assert result.skills == ["Python", "Django"]


def test_parse_and_validate_rejects_missing_field(
    parser: JSONOutputParser,
) -> None:
    raw_content = """
    {
        "name": "John Smith",
        "experience_years": 5
    }
    """

    with pytest.raises(StructuredOutputValidationException):
        parser.parse_and_validate(
            raw_content=raw_content,
            output_schema=CandidateOutput,
        )


def test_parse_and_validate_rejects_invalid_field_type(
    parser: JSONOutputParser,
) -> None:
    raw_content = """
    {
        "name": "John Smith",
        "experience_years": "five",
        "skills": ["Python"]
    }
    """

    with pytest.raises(StructuredOutputValidationException):
        parser.parse_and_validate(
            raw_content=raw_content,
            output_schema=CandidateOutput,
        )


def test_parse_and_validate_preserves_original_validation_error(
    parser: JSONOutputParser,
) -> None:
    raw_content = '{"name": "John Smith"}'

    with pytest.raises(StructuredOutputValidationException) as exc_info:
        parser.parse_and_validate(
            raw_content=raw_content,
            output_schema=CandidateOutput,
        )

    assert isinstance(exc_info.value.__cause__, ValidationError)
