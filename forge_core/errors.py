"""Structured errors with a stable machine-readable code and HTTP status.

Every error returned by the gateway has the shape::

    {"error": {"type": ..., "code": ..., "message": ..., "request_id": ...}}
"""

from __future__ import annotations


class ForgeError(Exception):
    status: int = 500
    type: str = "server_error"
    code: str = "internal_error"

    def __init__(self, message: str, *, code: str | None = None, status: int | None = None,
                 retry_after_s: float | None = None) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code
        if status is not None:
            self.status = status
        self.retry_after_s = retry_after_s


class InvalidRequest(ForgeError):
    status, type, code = 400, "invalid_request_error", "invalid_request"


class Unauthorized(ForgeError):
    status, type, code = 401, "authentication_error", "invalid_api_key"


class Forbidden(ForgeError):
    status, type, code = 403, "permission_error", "insufficient_permissions"


class NotFound(ForgeError):
    status, type, code = 404, "not_found_error", "not_found"


class Conflict(ForgeError):
    status, type, code = 409, "conflict_error", "conflict"


class NotImplementedOp(ForgeError):
    status, type, code = 501, "not_implemented_error", "not_implemented"


class RateLimited(ForgeError):
    status, type, code = 429, "rate_limit_error", "rate_limited"


class Overloaded(ForgeError):
    status, type, code = 503, "overloaded_error", "overloaded"


class ServiceUnavailable(ForgeError):
    status, type, code = 503, "unavailable_error", "model_unavailable"


class DeadlineExceeded(ForgeError):
    status, type, code = 504, "timeout_error", "deadline_exceeded"
