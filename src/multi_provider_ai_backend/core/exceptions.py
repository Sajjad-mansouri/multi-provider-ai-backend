from typing import Any


class ApplicationException(Exception):
    def __init__(self, message: str, code: str, status_code: int, details: Any = None) -> None:
        self.message = message
        self.code = code
        self.status_code = status_code
        self.details = details


class ResourceNotFoundException(ApplicationException):
    def __init__(
        self, message: str = "The requested resource was not found.", details: Any = None
    ) -> None:
        super().__init__(
            message=message, code="RESOURCE_NOT_FOUND", status_code=404, details=details
        )


class ResourceConflictException(ApplicationException):
    def __init__(
        self,
        message: str = "The requested operation conflicts with the current resource state.",
        details: Any = None,
    ):
        super().__init__(
            message=message, code="RESOURCE_CONFLICT", status_code=409, details=details
        )


class ServiceUnavailableException(ApplicationException):
    def __init__(
        self, message: str = "The requested service is currently unavailable.", details: Any = None
    ) -> None:
        super().__init__(
            message=message, code="SERVICE_UNAVAILABLE", status_code=503, details=details
        )


class ProviderAPIException(ApplicationException):
    def __init__(self, provider: str, message: str = "The AI provider request failed.") -> None:
        super().__init__(
            message=message,
            code="PROVIDER_API_ERROR",
            status_code=502,
            details={"provider": provider},
        )
