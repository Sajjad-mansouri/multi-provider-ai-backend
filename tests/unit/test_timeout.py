import math

import httpx
import pytest
from pydantic import ValidationError

from multi_provider_ai_backend.core.config import Settings
from multi_provider_ai_backend.resilience.timeout import TimeoutPolicy


def test_timeout_policy_uses_default_values() -> None:
    policy = TimeoutPolicy()

    assert policy.connect == 5.0
    assert policy.read == 30.0
    assert policy.write == 10.0
    assert policy.pool == 5.0


def test_timeout_policy_create_httpx_timeout() -> None:
    policy = TimeoutPolicy(
        connect=2.0,
        read=20.0,
        write=8.0,
        pool=3.0,
    )
    timeout = policy.to_httpx_timeout()

    assert isinstance(timeout, httpx.Timeout)
    assert timeout.connect == 2.0
    assert timeout.read == 20.0
    assert timeout.write == 8.0
    assert timeout.pool == 3.0


@pytest.mark.parametrize("field", ["connect", "read", "write", "pool"])
@pytest.mark.parametrize("value", [0.0, -1.0, math.inf, -math.inf, math.nan])
def test_timeout_policy_rejects_invalid_values(field: str, value: float) -> None:
    with pytest.raises(ValueError):
        TimeoutPolicy(**{field: value})


@pytest.mark.parametrize(
    "field",
    [
        "provider_connect_timeout",
        "provider_read_timeout",
        "provider_write_timeout",
        "provider_pool_timeout",
    ],
)
@pytest.mark.parametrize("value", [0.0, -1.0, math.inf, -math.inf, math.nan])
def test_settings_reject_invalid_provider_timeouts(field: str, value: float) -> None:
    with pytest.raises(ValidationError):
        Settings(**{field: value})
