"""Pydantic data models for LLM requests, responses, and sanitized validation diagnostics."""

from typing import Any

from pydantic import BaseModel, Field, ValidationError

_VALIDATION_TYPE_CATEGORY_MAP: dict[str, str] = {
    "enum": "invalid_enum",
    "literal_error": "invalid_enum",
    "greater_than_equal": "score_out_of_range",
    "less_than_equal": "score_out_of_range",
    "greater_than": "score_out_of_range",
    "less_than": "score_out_of_range",
    "finite_number": "non_finite_score",
    "string_too_long": "maximum_length_exceeded",
    "too_long": "maximum_length_exceeded",
    "string_too_short": "minimum_length_not_met",
    "too_short": "minimum_length_not_met",
    "missing": "missing_field",
    "value_error": "value_constraint_violation",
    "float_type": "invalid_type",
    "float_parsing": "invalid_type",
    "int_type": "invalid_type",
    "int_parsing": "invalid_type",
    "string_type": "invalid_type",
    "bool_type": "invalid_type",
    "list_type": "invalid_type",
    "dict_type": "invalid_type",
}


class ValidationDiagnosticItem(BaseModel):
    """Sanitized field-level Pydantic validation error metadata (never stores raw input)."""

    field_path: str = Field(..., max_length=160)
    error_category: str = Field(..., max_length=64)
    expected_constraint: str = Field(default="", max_length=160)
    schema_version: str = Field(default="", max_length=64)


def summarize_validation_errors(
    exc: ValidationError,
    *,
    schema_version: str = "",
    limit: int = 8,
) -> list[dict[str, str]]:
    """Extract sanitized field paths, categories, and constraints without raw input values."""
    diagnostics: list[dict[str, str]] = []
    for err in exc.errors(include_url=False, include_input=False)[:limit]:
        loc_parts = [str(part) for part in err.get("loc", ())]
        field_path = ".".join(loc_parts) if loc_parts else "__root__"
        raw_type = str(err.get("type") or "validation_error")
        category = _VALIDATION_TYPE_CATEGORY_MAP.get(raw_type, raw_type)

        ctx = err.get("ctx") or {}
        constraint = ""
        if isinstance(ctx, dict) and ctx:
            safe_ctx = [f"{k}={v}" for k, v in list(ctx.items())[:3] if k != "error"]
            if safe_ctx:
                constraint = ", ".join(safe_ctx)
        if not constraint:
            constraint = str(err.get("msg") or raw_type)
        # Never preserve arbitrary error text longer than bound
        diagnostics.append(
            ValidationDiagnosticItem(
                field_path=field_path[:160],
                error_category=category[:64],
                expected_constraint=constraint[:160],
                schema_version=schema_version[:64],
            ).model_dump(mode="json")
        )
    return diagnostics


class TokenUsage(BaseModel):
    """Token consumption metrics for an LLM generation run."""

    prompt_tokens: int = Field(default=0, description="Tokens in prompt/system instruction")
    completion_tokens: int = Field(default=0, description="Tokens generated in candidate output")
    thinking_tokens: int = Field(default=0, description="Reasoning/thinking tokens reported")
    cached_tokens: int = Field(default=0, description="Cached prompt tokens reported")
    total_tokens: int = Field(default=0, description="Total tokens consumed")
    has_usage_metadata: bool = Field(
        default=False, description="True when upstream provider returned usageMetadata"
    )


class LLMRequest(BaseModel):
    """Standardized payload for invoking an LLM provider."""

    prompt: str = Field(..., description="User prompt text")
    system_instruction: str | None = Field(
        default=None, description="System instructions establishing model persona/rules"
    )
    temperature: float = Field(
        default=0.2, ge=0.0, le=2.0, description="Sampling temperature"
    )
    max_tokens: int | None = Field(
        default=None, ge=1, description="Maximum tokens to generate"
    )
    response_schema: dict[str, Any] | None = Field(
        default=None, description="Optional JSON Schema dict for structured output"
    )
    response_mime_type: str | None = Field(
        default=None, description="Optional MIME type (e.g. 'application/json')"
    )
    schema_version: str | None = Field(
        default=None, description="Optional schema identifier for sanitized diagnostics"
    )
    max_retries_override: int | None = Field(
        default=None,
        ge=0,
        le=5,
        description="Optional per-request ceiling overriding provider max_retries",
    )
    wall_deadline_seconds: float | None = Field(
        default=None,
        gt=0.0,
        description="Optional shared wall-clock deadline covering HTTP calls and backoffs",
    )


class LLMResponse(BaseModel):
    """Standardized result returned by an LLM provider."""

    text: str = Field(..., description="Generated text content")
    raw: dict[str, Any] = Field(
        default_factory=dict, description="Raw provider payload"
    )
    usage: TokenUsage = Field(
        default_factory=TokenUsage, description="Token consumption metrics"
    )
    model: str = Field(default="", description="Identifier of the model that generated output")
    finish_reason: str | None = Field(
        default=None, description="Termination status, e.g. 'STOP', 'MAX_TOKENS'"
    )
    http_status: int | None = Field(default=None, description="Upstream HTTP status code")
