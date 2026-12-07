from sqlalchemy import CheckConstraint, UniqueConstraint, inspect

from multi_provider_ai_backend.models import UsageRecord


def test_usage_record_table_name() -> None:
    assert UsageRecord.__tablename__ == "usage_records"


def test_usage_record_columns() -> None:
    mapper = inspect(UsageRecord)

    expected_columns = {
        "id",
        "request_id",
        "provider",
        "model",
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "cached_input_tokens",
        "estimated_cost",
        "status",
        "created_at",
        "updated_at",
    }

    assert set(mapper.columns.keys()) == expected_columns


def test_usage_record_primary_key() -> None:
    mapper = inspect(UsageRecord)

    assert [column.name for column in mapper.primary_key] == ["id"]


def test_request_id_is_unique_and_not_nullable() -> None:
    table = UsageRecord.__table__

    request_id = table.c.request_id

    assert request_id.nullable is False
    assert any(
        isinstance(constraint, UniqueConstraint)
        and list(constraint.columns.keys()) == ["request_id"]
        for constraint in table.constraints
    )


def test_token_columns_have_non_negative_constraints() -> None:
    table = UsageRecord.__table__

    expected_constraints = {
        "ck_usage_records_input_tokens_non_negative",
        "ck_usage_records_output_tokens_non_negative",
        "ck_usage_records_total_tokens_non_negative",
    }

    actual_constraints = {
        constraint.name
        for constraint in table.constraints
        if isinstance(constraint, CheckConstraint)
    }

    assert expected_constraints.issubset(actual_constraints)


def test_estimated_cost_uses_decimal_numeric_type() -> None:
    column = UsageRecord.__table__.c.estimated_cost

    assert column.type.precision == 12
    assert column.type.scale == 8
    assert column.nullable is True
    assert column.default is None
    assert column.server_default is None


def test_timestamp_columns_are_inherited() -> None:
    table = UsageRecord.__table__

    assert table.c.created_at.server_default is not None
    assert table.c.updated_at.server_default is not None
    assert table.c.updated_at.onupdate is not None
