"""Exceptions for the centralized LLM provider layer."""


from typing import Any


class LLMError(Exception):
    """Base exception for all LLM provider errors."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class GeminiConfigError(LLMError):
    """Raised when Gemini configuration is invalid or GEMINI_API_KEY is missing."""


class GeminiAuthError(LLMError):
    """Raised when Gemini API authentication or authorization fails (HTTP 401/403)."""


class GeminiQuotaExceededError(LLMError):
    """Raised when Gemini API rate limit or quota is exhausted (HTTP 429)."""


class GeminiTimeoutError(LLMError):
    """Raised when a Gemini API request times out."""


class GeminiResponseError(LLMError):
    """Raised when the LLM returns an unparseable, malformed, or schema-invalid response."""

    def __init__(
        self,
        message: str,
        *,
        usage: Any = None,
        finish_reason: str | None = None,
        http_status: int | None = None,
        failure_category: str | None = None,
        http_attempts: int | None = None,
        model: str | None = None,
        schema_version: str | None = None,
        validation_errors: list[dict[str, str]] | None = None,
    ) -> None:
        super().__init__(message)
        self.usage = usage
        self.finish_reason = finish_reason
        self.http_status = http_status
        self.failure_category = failure_category
        self.http_attempts = http_attempts
        self.model = model
        self.schema_version = schema_version
        self.validation_errors = validation_errors or []


class GeminiAPIError(LLMError):
    """Raised when the Gemini API returns an upstream server error or unexpected response."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
