import asyncio

from multi_provider_ai_backend.observability.context import (
    get_request_id,
    reset_request_id,
    set_request_id,
)


def test_request_id_is_none_by_default() -> None:
    assert get_request_id() is None


def test_request_id_can_be_set_and_reset() -> None:
    token = set_request_id("request-123")

    try:
        assert get_request_id() == "request-123"
    finally:
        reset_request_id(token)

    assert get_request_id() is None


def test_nested_request_context_restores_previous_value() -> None:
    outer_token = set_request_id("outer-request")

    try:
        assert get_request_id() == "outer-request"

        inner_token = set_request_id("inner-request")

        try:
            assert get_request_id() == "inner-request"
        finally:
            reset_request_id(inner_token)

        assert get_request_id() == "outer-request"
    finally:
        reset_request_id(outer_token)

    assert get_request_id() is None


async def _read_request_id(
    request_id: str,
    delay: float,
) -> str | None:
    token = set_request_id(request_id)

    try:
        await asyncio.sleep(delay)
        return get_request_id()
    finally:
        reset_request_id(token)


async def test_request_context_is_isolated_between_async_tasks() -> None:
    results = await asyncio.gather(
        _read_request_id("request-a", 0.02),
        _read_request_id("request-b", 0.01),
    )

    assert results == ["request-a", "request-b"]
    assert get_request_id() is None
