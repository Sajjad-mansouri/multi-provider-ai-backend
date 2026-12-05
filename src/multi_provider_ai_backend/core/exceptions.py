from typing import Any


class ApplicationException(Exception):
    def __init__(
        self,
        message: str,
        code: str,
        status_code: int,
        details: Any = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.details = details


class ResourceNotFoundException(ApplicationException):
    def __init__(
        self,
        message: str = "The requested resource was not found.",
        details: Any = None,
    ) -> None:
        super().__init__(
            message=message,
            code="RESOURCE_NOT_FOUND",
            status_code=404,
            details=details,
        )


class ResourceConflictException(ApplicationException):
    def __init__(
        self,
        message: str = "The requested operation conflicts with the current resource state.",
        details: Any = None,
    ) -> None:
        super().__init__(
            message=message,
            code="RESOURCE_CONFLICT",
            status_code=409,
            details=details,
        )


class ServiceUnavailableException(ApplicationException):
    def __init__(
        self,
        message: str = "The requested service is currently unavailable.",
        details: Any = None,
    ) -> None:
        super().__init__(
            message=message,
            code="SERVICE_UNAVAILABLE",
            status_code=503,
            details=details,
        )


class CircuitBreakerOpenException(ApplicationException):
    def __init__(
        self,
        provider: str,
        retry_after_seconds: float,
    ) -> None:
        super().__init__(
            message=f"Circuit breaker is open for provider '{provider}'.",
            code="PROVIDER_CIRCUIT_OPEN",
            status_code=503,
            details={
                "provider": provider,
                "retry_after_seconds": round(retry_after_seconds, 2),
            },
        )

        self.provider = provider
        self.retry_after_seconds = retry_after_seconds


class ProviderAPIException(ApplicationException):
    RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})

    def __init__(
        self,
        provider: str,
        message: str = "The AI provider request failed.",
        provider_status_code: int | None = None,
        retryable: bool | None = None,
        retry_after: str | None = None,
    ) -> None:
        super().__init__(
            message=message,
            code="PROVIDER_API_ERROR",
            status_code=502,
            details={
                "provider": provider,
                "provider_status_code": provider_status_code,
            },
        )

        self.provider = provider
        self.provider_status_code = provider_status_code
        self.retry_after = retry_after

        if retryable is None:
            retryable = (
                provider_status_code in self.RETRYABLE_STATUS_CODES
                if provider_status_code is not None
                else False
            )

        self.retryable = retryable


class StructuredOutputParsingException(ApplicationException):
    def __init__(self, message: str = "The AI provider returned invalid JSON.") -> None:
        super().__init__(
            message=message,
            code="STRUCTURED_OUTPUT_INVALID_JSON",
            status_code=502,
        )


class StructuredOutputValidationException(ApplicationException):
    def __init__(
        self,
        message: str = "The AI provider returned data that does not match the expected schema.",
    ) -> None:
        super().__init__(
            message=message,
            code="STRUCTURED_OUTPUT_SCHEMA_MISMATCH",
            status_code=502,
        )
