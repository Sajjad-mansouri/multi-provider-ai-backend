import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from multi_provider_ai_backend.core.exceptions import ApplicationException
from multi_provider_ai_backend.schemas.errors import ErrorDetail, ErrorResponse

logger = logging.getLogger()


def create_error_response(
    status_code: int, code: str, message: str, request_id: str | None, details: Any = None
) -> JSONResponse:

    error_respons = ErrorResponse(
        error=ErrorDetail(code=code, message=message, details=details, request_id=request_id)
    )

    return JSONResponse(status_code=status_code, content=error_respons.model_dump(mode="json"))


async def application_exception_handler(
    request: Request,
    exc: ApplicationException,
) -> JSONResponse:
    return create_error_response(
        status_code=exc.status_code,
        code=exc.code,
        message=exc.message,
        request_id=getattr(request.state, "request_id", None),
    )


async def http_exception_handler(
    request: Request,
    exc: StarletteHTTPException,
) -> JSONResponse:
    public_messages = {
        400: "Bad request.",
        401: "Authentication required.",
        403: "Permission denied.",
        404: "Resource not found.",
        405: "Method not allowed.",
        409: "Request conflict.",
        413: "Request body is too large.",
        415: "Unsupported media type.",
        422: "Request validation failed.",
        429: "Too many requests.",
    }

    message = public_messages.get(
        exc.status_code,
        "HTTP request failed.",
    )

    return create_error_response(
        status_code=exc.status_code,
        code="HTTP_ERROR",
        message=message,
        request_id=getattr(request.state, "request_id", None),
    )


async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    validation_errors = [
        {
            "location": list(error["loc"]),
            "message": error["msg"],
            "type": error["type"],
        }
        for error in exc.errors()
    ]

    return create_error_response(
        status_code=422,
        code="VALIDATION_ERROR",
        message="Request Validation failed.",
        request_id=getattr(request.state, "request_id", None),
        details=validation_errors,
    )


async def unexpected_exception_handler(request: Request, exc: Exception) -> JSONResponse:

    request_id = getattr(request.state, "request_id", None)

    logger.exception("Unhandled application exception", extra={"request_id": request_id})

    return create_error_response(
        status_code=500,
        code="INTERNAL_SERVER_ERROR",
        message="An unexpected error occurred.",
        request_id=request_id,
    )


def register_exception_handlers(app: FastAPI) -> None:
    app.add_exception_handler(ApplicationException, application_exception_handler)

    app.add_exception_handler(StarletteHTTPException, http_exception_handler)

    app.add_exception_handler(RequestValidationError, validation_exception_handler)

    app.add_exception_handler(Exception, unexpected_exception_handler)
