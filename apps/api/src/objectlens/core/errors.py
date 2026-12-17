"""Application error types and consistent error envelopes."""

from __future__ import annotations

from typing import Any


class AppError(Exception):
    """Base error rendered as a structured JSON envelope."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        status_code: int = 400,
        details: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.details = details or {}
        self.headers = headers or {}


class UnauthorizedError(AppError):
    def __init__(self, message: str = "Authentication required") -> None:
        super().__init__("unauthorized", message, status_code=401)


class ForbiddenError(AppError):
    def __init__(self, message: str = "Access denied") -> None:
        super().__init__("forbidden", message, status_code=403)


class NotFoundError(AppError):
    def __init__(self, message: str = "Resource not found") -> None:
        super().__init__("not_found", message, status_code=404)


class ConflictError(AppError):
    def __init__(self, message: str, *, code: str = "conflict") -> None:
        super().__init__(code, message, status_code=409)


class ValidationAppError(AppError):
    def __init__(self, message: str, *, code: str = "validation_error") -> None:
        super().__init__(code, message, status_code=422)


class RateLimitError(AppError):
    def __init__(self, message: str = "Too many requests") -> None:
        super().__init__("rate_limited", message, status_code=429)


class PayloadTooLargeError(AppError):
    def __init__(self, message: str = "Payload too large") -> None:
        super().__init__("payload_too_large", message, status_code=413)


class UnsupportedMediaError(AppError):
    def __init__(self, message: str = "Unsupported media") -> None:
        super().__init__("unsupported_media", message, status_code=415)


class CapabilityUnavailableError(AppError):
    def __init__(self, message: str) -> None:
        super().__init__("capability_unavailable", message, status_code=503)


class CapacityError(AppError):
    def __init__(self, message: str = "Server capacity exceeded") -> None:
        super().__init__("capacity_exceeded", message, status_code=503)
