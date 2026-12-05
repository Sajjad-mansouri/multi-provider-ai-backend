from multi_provider_ai_backend.resilience.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerPolicy,
)


class CircuitBreakerRegistry:
    def __init__(
        self,
        providers: tuple[str, ...] = ("gemini", "coarena"),
        policy: CircuitBreakerPolicy | None = None,
    ) -> None:
        if len(providers) != len(set(providers)):
            raise ValueError("Provider names must be unique.")

        self._breakers = {
            provider: CircuitBreaker(
                provider=provider,
                policy=policy,
            )
            for provider in providers
        }

    def get(self, provider: str) -> CircuitBreaker:
        try:
            return self._breakers[provider]

        except KeyError as exc:
            raise ValueError(f"No circuit breaker registered for provider '{provider}'.") from exc
