import pytest

from multi_provider_ai_backend.resilience.circuit_breaker import (
    CircuitBreakerPolicy,
    CircuitState,
)
from multi_provider_ai_backend.resilience.circuit_breaker_registry import (
    CircuitBreakerRegistry,
)


def test_registry_creates_separate_breakers_for_providers() -> None:
    registry = CircuitBreakerRegistry(
        providers=("gemini", "coarena"),
    )

    gemini_breaker = registry.get("gemini")
    coarena_breaker = registry.get("coarena")

    assert gemini_breaker is not coarena_breaker
    assert gemini_breaker.state == CircuitState.CLOSED
    assert coarena_breaker.state == CircuitState.CLOSED


def test_registry_returns_same_breaker_instance() -> None:
    registry = CircuitBreakerRegistry()

    first = registry.get("gemini")
    second = registry.get("gemini")

    assert first is second


def test_registry_rejects_unknown_provider() -> None:
    registry = CircuitBreakerRegistry()

    with pytest.raises(ValueError):
        registry.get("unknown")


def test_registry_rejects_duplicate_providers() -> None:
    with pytest.raises(ValueError):
        CircuitBreakerRegistry(
            providers=("gemini", "gemini"),
        )


def test_registry_applies_shared_policy() -> None:
    policy = CircuitBreakerPolicy(
        failure_threshold=7,
        recovery_timeout=45.0,
    )

    registry = CircuitBreakerRegistry(policy=policy)

    assert registry.get("gemini").policy is policy
    assert registry.get("coarena").policy is policy
