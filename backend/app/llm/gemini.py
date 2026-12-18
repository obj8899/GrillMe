"""Gemini LLM Provider implementation using async HTTP transport and Google GenAI APIs."""

import asyncio
import json
import logging
import random
import re
import threading
import time
from contextvars import ContextVar
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, TypeVar, cast

import httpx
from pydantic import BaseModel, ValidationError

from backend.app.core.config import settings
from backend.app.llm.base import BaseLLMProvider
from backend.app.llm.exceptions import (
    GeminiAPIError,
    GeminiAuthError,
    GeminiConfigError,
    GeminiQuotaExceededError,
    GeminiResponseError,
    GeminiTimeoutError,
)
from backend.app.llm.models import (
    LLMRequest,
    LLMResponse,
    TokenUsage,
    summarize_validation_errors,
)

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

DEFAULT_GEMINI_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta"
_HTTP_ATTEMPTS_VAR: ContextVar[int] = ContextVar("gemini_http_attempts", default=0)


def mask_api_key(api_key: str | None) -> str:
    """Mask an API key for safe display in logs, debug strings, and repr.

    Guarantees that raw secret tokens are never output in logs or error messages.
    """
    if not api_key:
        return "<none>"
    cleaned = api_key.strip()
    if len(cleaned) <= 8:
        return "********"
    return f"{cleaned[:4]}...{cleaned[-4:]}"


_PERMANENT_QUOTA_PATTERNS: tuple[str, ...] = (
    "exceeded your current quota",
    "check your plan",
    "billing",
    "insufficient_quota",
    "daily limit exceeded",
    '"quota_limit_value": "0"',
    '"quota_limit_value":"0"',
    "limit: 0",
    "free_tier_requests, limit: 0",
)


def _is_permanent_quota_exhaustion(body_text: str) -> bool:
    """Return True when HTTP 429 body indicates plan/billing/daily quota exhaustion."""
    low = (body_text or "").lower()
    return any(pat in low for pat in _PERMANENT_QUOTA_PATTERNS)


def _parse_retry_after_seconds(headers: httpx.Headers | Any) -> float | None:
    """Parse HTTP Retry-After header (seconds or HTTP-date) safely."""
    if headers is None or not hasattr(headers, "get"):
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if not raw:
        return None
    cleaned = str(raw).strip()
    try:
        secs = float(cleaned)
        if secs >= 0.0:
            return min(30.0, secs)
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        delta = (dt - datetime.now(UTC)).total_seconds()
        return max(0.0, min(30.0, delta))
    except Exception:
        return None


def _sanitize_error_text(text: str, api_key: str | None) -> str:
    """Scrub raw API key from any error text or upstream error message."""
    if not api_key or not text:
        return text
    return text.replace(api_key, mask_api_key(api_key))


def _clean_json_markdown(text: str) -> str:
    """Strip markdown code fence wrapper (```json ... ```) if present."""
    trimmed = text.strip()
    if trimmed.startswith("```"):
        match = re.search(r"^```(?:json)?\s*([\s\S]*?)\s*```$", trimmed)
        if match:
            return match.group(1).strip()
    return trimmed


_GEMINI_SCHEMA_ALLOWED_KEYS: frozenset[str] = frozenset(
    {
        "type",
        "description",
        "enum",
        "items",
        "properties",
        "required",
        "nullable",
        "format",
        "minimum",
        "maximum",
    }
)


def _sanitize_gemini_schema(raw_schema: dict[str, Any]) -> dict[str, Any]:
    """Convert Pydantic JSON Schema into Gemini REST v1beta OpenAPI-subset Schema.

    Inlines $defs/$ref, unwraps nullable anyOf unions, and strips keywords rejected
    by Gemini generationConfig.responseSchema ($defs, $ref, title, default, etc.).
    """
    defs: dict[str, Any] = {}
    for defs_key in ("$defs", "definitions"):
        raw_defs = raw_schema.get(defs_key)
        if isinstance(raw_defs, dict):
            defs.update(raw_defs)

    def _transform(node: Any, seen_refs: set[str]) -> dict[str, Any]:
        if not isinstance(node, dict):
            return {"type": "string"}

        working: dict[str, Any] = dict(node)

        # Inline $ref against top-level definitions
        ref_val = working.pop("$ref", None)
        if isinstance(ref_val, str):
            ref_name = ref_val.rsplit("/", 1)[-1]
            if ref_name in defs and ref_name not in seen_refs:
                target = _transform(defs[ref_name], seen_refs | {ref_name})
                for key, val in working.items():
                    if key in _GEMINI_SCHEMA_ALLOWED_KEYS and key not in target:
                        target[key] = val
                return target
            return {"type": "object"}

        # Flatten Pydantic Optional / anyOf unions
        any_of = working.pop("anyOf", None)
        if isinstance(any_of, list) and any_of:
            nullable = any(isinstance(b, dict) and b.get("type") == "null" for b in any_of)
            non_null = [
                b for b in any_of if not (isinstance(b, dict) and b.get("type") == "null")
            ]
            chosen = _transform(non_null[0] if non_null else {"type": "string"}, seen_refs)
            if nullable:
                chosen["nullable"] = True
            if "description" in working and "description" not in chosen:
                chosen["description"] = working["description"]
            return chosen

        cleaned: dict[str, Any] = {}
        for key, val in working.items():
            if key not in _GEMINI_SCHEMA_ALLOWED_KEYS:
                continue
            if key == "properties" and isinstance(val, dict):
                cleaned["properties"] = {
                    str(prop_k): _transform(prop_v, seen_refs)
                    for prop_k, prop_v in val.items()
                }
            elif key == "items" and isinstance(val, dict):
                cleaned["items"] = _transform(val, seen_refs)
            elif key == "type" and val == "null":
                cleaned["type"] = "string"
                cleaned["nullable"] = True
            else:
                cleaned[key] = val

        if "type" not in cleaned and "properties" in cleaned:
            cleaned["type"] = "object"
        return cleaned

    return _transform(raw_schema, set())


_UNSET = object()


class GeminiLLMProvider(BaseLLMProvider):
    """Asynchronous Gemini LLM provider using direct REST API transport.

    Supports Gemini 2.5 Flash models with bounded exponential backoff
    retries, rate-limit handling, structured output validation, and strict key redaction.
    """

    def __init__(
        self,
        api_key: str | None | object = _UNSET,
        model: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        client: httpx.AsyncClient | None = None,
        base_url: str = DEFAULT_GEMINI_ENDPOINT,
    ) -> None:
        if api_key is _UNSET:
            self.api_key = settings.gemini_api_key
        else:
            self.api_key = cast(str | None, api_key)
        self.model = model or settings.gemini_model
        self.timeout = timeout if timeout is not None else settings.gemini_timeout_seconds
        self.max_retries = (
            max_retries if max_retries is not None else settings.gemini_max_retries
        )
        self.base_url = base_url.rstrip("/")
        self._external_client = client is not None
        self._client = client
        self._client_loop: asyncio.AbstractEventLoop | None = None
        self._client_lock = threading.Lock()
        self._clients_by_loop: dict[
            int, tuple[asyncio.AbstractEventLoop | None, httpx.AsyncClient]
        ] = {}

    @property
    def last_http_attempts(self) -> int:
        """Context-local count of HTTP attempts performed during the latest call."""
        return _HTTP_ATTEMPTS_VAR.get()

    def __repr__(self) -> str:
        return (
            f"GeminiLLMProvider(model={self.model!r}, "
            f"api_key={mask_api_key(self.api_key)!r}, "
            f"timeout={self.timeout}, max_retries={self.max_retries})"
        )

    async def _get_client(self) -> httpx.AsyncClient:
        """Lazily initialize or return an HTTP client isolated to the active event loop.

        Using loop-scoped internal clients under a thread lock ensures concurrent
        worker threads running independent asyncio loops never race on or close
        another session's httpx.AsyncClient.
        """
        if self._external_client and self._client is not None:
            return self._client

        try:
            running_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        loop_key = id(running_loop) if running_loop is not None else 0
        with self._client_lock:
            # Drop stale entries whose loops have already closed
            stale_keys = [
                k
                for k, (lp, cl) in self._clients_by_loop.items()
                if (lp is not None and lp.is_closed())
                or getattr(cl, "is_closed", False) is True
            ]
            for k in stale_keys:
                self._clients_by_loop.pop(k, None)

            entry = self._clients_by_loop.get(loop_key)
            if entry is not None:
                _, existing = entry
                if getattr(existing, "is_closed", False) is not True:
                    self._client = existing
                    self._client_loop = running_loop
                    return existing

            new_client = httpx.AsyncClient(timeout=self.timeout)
            self._clients_by_loop[loop_key] = (running_loop, new_client)
            self._client = new_client
            self._client_loop = running_loop
            return new_client

    async def aclose_current_loop(self) -> None:
        """Close the internal HTTP client bound to the current running event loop."""
        if self._external_client:
            return
        try:
            running_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        loop_key = id(running_loop) if running_loop is not None else 0
        client_to_close: httpx.AsyncClient | None = None
        with self._client_lock:
            entry = self._clients_by_loop.pop(loop_key, None)
            if entry is not None:
                client_to_close = entry[1]
            if self._client is client_to_close:
                self._client = None
                self._client_loop = None
        if client_to_close is not None and getattr(client_to_close, "is_closed", False) is not True:
            await client_to_close.aclose()

    async def aclose(self) -> None:
        """Close all internally owned HTTP clients bound to the active loop or still open."""
        if self._external_client:
            return
        try:
            running_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        to_close: list[httpx.AsyncClient] = []
        with self._client_lock:
            remaining: dict[int, tuple[asyncio.AbstractEventLoop | None, httpx.AsyncClient]] = {}
            for k, (lp, cl) in self._clients_by_loop.items():
                if lp is None or lp is running_loop:
                    to_close.append(cl)
                elif lp.is_closed():
                    # Loop already closed; cannot await on it cleanly
                    continue
                else:
                    remaining[k] = (lp, cl)
            self._clients_by_loop = remaining
            if self._client in to_close or not remaining:
                self._client = None
                self._client_loop = None

        for cl in to_close:
            if getattr(cl, "is_closed", False) is not True:
                await cl.aclose()

    def _verify_api_key(self) -> str:
        """Ensure API key is configured before attempting generation."""
        if not self.api_key or not self.api_key.strip():
            raise GeminiConfigError(
                "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY in your "
                "environment or .env file to enable LLM-powered features."
            )
        return self.api_key.strip()

    def _build_url(self) -> str:
        """Construct the Gemini generateContent API URL."""
        return f"{self.base_url}/models/{self.model}:generateContent"

    def _build_payload(self, request: LLMRequest) -> dict[str, Any]:
        """Construct the Gemini REST API JSON payload."""
        payload: dict[str, Any] = {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": request.prompt}],
                }
            ],
            "generationConfig": {
                "temperature": request.temperature,
            },
        }

        if request.system_instruction:
            payload["systemInstruction"] = {
                "parts": [{"text": request.system_instruction}],
            }

        generation_config = payload["generationConfig"]
        if request.max_tokens is not None:
            generation_config["maxOutputTokens"] = request.max_tokens

        if request.response_mime_type:
            generation_config["responseMimeType"] = request.response_mime_type

        if request.response_schema is not None:
            generation_config["responseSchema"] = _sanitize_gemini_schema(
                request.response_schema
            )

        return payload

    async def _execute_with_retries(
        self,
        payload: dict[str, Any],
        *,
        max_retries_override: int | None = None,
        wall_deadline_seconds: float | None = None,
    ) -> dict[str, Any]:
        """Execute HTTP POST to Gemini API with bounded backoff, Retry-After & shared deadline."""
        _HTTP_ATTEMPTS_VAR.set(0)
        key = self._verify_api_key()
        client = await self._get_client()
        url = self._build_url()
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": key,
        }

        effective_max_retries = (
            max(0, self.max_retries)
            if max_retries_override is None
            else max(0, max_retries_override)
        )
        deadline: float | None = (
            time.monotonic() + max(0.1, float(wall_deadline_seconds))
            if wall_deadline_seconds is not None
            else None
        )

        last_exception: Exception | None = None
        base_delay = 1.0
        attempts = 0

        def _attach_attempts(exc: BaseException, http_status: int | None = None) -> BaseException:
            exc.http_attempts = attempts  # type: ignore[attr-defined]
            if http_status is not None and not getattr(exc, "http_status", None):
                exc.http_status = http_status  # type: ignore[attr-defined]
            if not getattr(exc, "model", None):
                exc.model = self.model  # type: ignore[attr-defined]
            return exc

        def _remaining_budget() -> float | None:
            if deadline is None:
                return None
            return deadline - time.monotonic()

        def _compute_retry_delay(
            attempt_idx: int, retry_after_s: float | None = None
        ) -> float | None:
            jitter = random.uniform(0.1, 0.5)
            backoff = min(10.0, (base_delay * (2**attempt_idx)) + jitter)
            delay = max(backoff, retry_after_s) if retry_after_s is not None else backoff
            rem = _remaining_budget()
            if rem is not None:
                # Never sleep past the shared deadline or when <0.25s remains for next attempt
                if rem <= 0.25 or delay >= rem - 0.15:
                    return None
                if retry_after_s is not None and retry_after_s > rem - 0.15:
                    return None
            return float(delay)

        for attempt in range(effective_max_retries + 1):
            rem_pre = _remaining_budget()
            if rem_pre is not None and rem_pre <= 0.05:
                raise _attach_attempts(
                    GeminiTimeoutError(
                        f"Gemini API shared deadline ({wall_deadline_seconds}s) exhausted "
                        f"after {attempts} attempt(s)."
                    )
                )

            attempts += 1
            _HTTP_ATTEMPTS_VAR.set(attempts)
            try:
                if rem_pre is not None:
                    post_coro = client.post(url, json=payload, headers=headers)
                    response = await asyncio.wait_for(
                        post_coro,
                        timeout=max(0.05, min(float(self.timeout), rem_pre)),
                    )
                else:
                    response = await client.post(url, json=payload, headers=headers)

                # HTTP Success
                if response.status_code == 200:
                    try:
                        data = cast(dict[str, Any], response.json())
                        if isinstance(data, dict):
                            data = {**data, "_http_attempts": attempts}
                        return data
                    except Exception as exc:
                        raise _attach_attempts(
                            GeminiResponseError(
                                f"Failed to decode Gemini JSON response: {exc}",
                                http_status=200,
                                failure_category="invalid_json",
                                model=self.model,
                            ),
                            200,
                        ) from exc

                # Non-200 responses
                status = response.status_code
                error_body = response.text
                sanitized_body = _sanitize_error_text(error_body, key)
                retry_after_s = _parse_retry_after_seconds(getattr(response, "headers", None))

                # Authentication / Authorization errors (Non-retryable)
                if status in (401, 403):
                    raise _attach_attempts(
                        GeminiAuthError(
                            f"Gemini API authentication failed (HTTP {status}): {sanitized_body}"
                        ),
                        status,
                    )

                # Client error / Bad Request (Non-retryable)
                if status == 400:
                    raise _attach_attempts(
                        GeminiResponseError(
                            f"Gemini API rejected request with HTTP 400: {sanitized_body}",
                            http_status=400,
                            failure_category="bad_request",
                            model=self.model,
                        ),
                        400,
                    )

                # Not Found (Non-retryable, e.g. invalid model name)
                if status == 404:
                    raise _attach_attempts(
                        GeminiAPIError(
                            f"Gemini model or endpoint not found (HTTP 404): {sanitized_body}",
                            status_code=404,
                        ),
                        404,
                    )

                # Rate Limit / Quota Exceeded (HTTP 429) - Permanent exhaustion fails fast
                if status == 429:
                    is_perm = _is_permanent_quota_exhaustion(error_body)
                    delay = (
                        None
                        if (is_perm or attempt >= effective_max_retries)
                        else _compute_retry_delay(attempt, retry_after_s=retry_after_s)
                    )
                    if delay is not None:
                        logger.warning(
                            "Gemini API rate limit exceeded (HTTP 429). Retrying in "
                            "%.2fs (attempt %d/%d)...",
                            delay,
                            attempt + 1,
                            effective_max_retries,
                        )
                        await asyncio.sleep(delay)
                        continue
                    raise _attach_attempts(
                        GeminiQuotaExceededError(
                            "Gemini API permanent quota exhausted (HTTP 429)."
                            if is_perm
                            else "Gemini API rate limit or quota exceeded (HTTP 429). "
                            "Please check your quota or retry later."
                        ),
                        429,
                    )

                # Server errors (500, 502, 503, 504) - Retryable if attempts & deadline remain
                if status in (500, 502, 503, 504):
                    delay = (
                        _compute_retry_delay(attempt, retry_after_s=retry_after_s)
                        if attempt < effective_max_retries
                        else None
                    )
                    if delay is not None:
                        logger.warning(
                            "Gemini API server error (HTTP %d). Retrying in "
                            "%.2fs (attempt %d/%d)...",
                            status,
                            delay,
                            attempt + 1,
                            effective_max_retries,
                        )
                        await asyncio.sleep(delay)
                        continue
                    raise _attach_attempts(
                        GeminiAPIError(
                            f"Gemini API server error (HTTP {status}) after "
                            f"{attempts - 1} retries: {sanitized_body}",
                            status_code=status,
                        ),
                        status,
                    )

                # Any other unexpected status code
                raise _attach_attempts(
                    GeminiAPIError(
                        f"Gemini API unexpected status {status}: {sanitized_body}",
                        status_code=status,
                    ),
                    status,
                )

            except (
                httpx.ConnectError,
                httpx.TimeoutException,
                httpx.RemoteProtocolError,
                TimeoutError,
            ) as exc:
                last_exception = exc
                delay = (
                    _compute_retry_delay(attempt)
                    if attempt < effective_max_retries
                    else None
                )
                if delay is not None:
                    logger.warning(
                        "Gemini network error (%s). Retrying in %.2fs (attempt %d/%d)...",
                        type(exc).__name__,
                        delay,
                        attempt + 1,
                        effective_max_retries,
                    )
                    await asyncio.sleep(delay)
                    continue

                if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
                    raise _attach_attempts(
                        GeminiTimeoutError(
                            f"Gemini API request timed out after {self.timeout}s "
                            f"({attempts - 1} retries)."
                        )
                    ) from exc

                raise _attach_attempts(
                    GeminiAPIError(f"Gemini network connection failed: {exc}")
                ) from exc

        if last_exception:
            raise _attach_attempts(
                GeminiAPIError(f"Gemini API request failed after retries: {last_exception}")
            ) from last_exception

        raise _attach_attempts(GeminiAPIError("Gemini API request failed with unknown error."))

    @staticmethod
    def _extract_usage(data: dict[str, Any]) -> TokenUsage:
        usage_meta = data.get("usageMetadata")
        if not isinstance(usage_meta, dict) or not usage_meta:
            return TokenUsage(has_usage_metadata=False)
        return TokenUsage(
            prompt_tokens=int(usage_meta.get("promptTokenCount", 0) or 0),
            completion_tokens=int(usage_meta.get("candidatesTokenCount", 0) or 0),
            thinking_tokens=int(usage_meta.get("thoughtsTokenCount", 0) or 0),
            cached_tokens=int(usage_meta.get("cachedContentTokenCount", 0) or 0),
            total_tokens=int(usage_meta.get("totalTokenCount", 0) or 0),
            has_usage_metadata=True,
        )

    async def generate_text(self, request: LLMRequest) -> LLMResponse:
        """Generate unstructured text from Gemini."""
        payload = self._build_payload(request)
        data = await self._execute_with_retries(
            payload,
            max_retries_override=request.max_retries_override,
            wall_deadline_seconds=request.wall_deadline_seconds,
        )
        usage = self._extract_usage(data if isinstance(data, dict) else {})
        http_attempts = (
            int(data.get("_http_attempts", 1) or 1) if isinstance(data, dict) else 1
        )
        schema_ver = request.schema_version or ""

        candidates = data.get("candidates", [])
        if not candidates:
            # Check for prompt blocking or safety filtering
            feedback = data.get("promptFeedback", {})
            block_reason = feedback.get("blockReason")
            if block_reason:
                raise GeminiResponseError(
                    f"Gemini generation was blocked by provider: {block_reason}",
                    usage=usage,
                    http_status=200,
                    failure_category="empty_candidate_response",
                    http_attempts=http_attempts,
                    model=self.model,
                    schema_version=schema_ver or None,
                )
            raise GeminiResponseError(
                "Gemini returned zero response candidates.",
                usage=usage,
                http_status=200,
                failure_category="empty_candidate_response",
                http_attempts=http_attempts,
                model=self.model,
                schema_version=schema_ver or None,
            )

        candidate = candidates[0]
        content_parts = candidate.get("content", {}).get("parts", [])
        text_pieces = [
            part.get("text", "") for part in content_parts if isinstance(part, dict)
        ]
        generated_text = "".join(text_pieces)

        return LLMResponse(
            text=generated_text,
            raw=data,
            usage=usage,
            model=self.model,
            finish_reason=candidate.get("finishReason"),
            http_status=200,
        )

    async def generate_structured(
        self, request: LLMRequest, response_model: type[T]
    ) -> tuple[T, LLMResponse]:
        """Generate structured JSON parsed and validated into a Pydantic model.

        Enforces response_mime_type='application/json' and schema validation.
        """
        req_copy = request.model_copy(deep=True)
        req_copy.response_mime_type = "application/json"

        # If caller hasn't provided a response_schema dict, derive and sanitize it for Gemini
        if req_copy.response_schema is None:
            try:
                req_copy.response_schema = _sanitize_gemini_schema(
                    response_model.model_json_schema()
                )
            except Exception as exc:
                logger.debug("Could not derive model_json_schema for Gemini request: %s", exc)

        llm_response = await self.generate_text(req_copy)
        raw_dict = llm_response.raw if isinstance(llm_response.raw, dict) else {}
        http_attempts = int(raw_dict.get("_http_attempts", 1) or 1)
        schema_ver = req_copy.schema_version or getattr(response_model, "__name__", "")
        raw_text = llm_response.text
        cleaned_text = _clean_json_markdown(raw_text)

        if not cleaned_text:
            raise GeminiResponseError(
                "Gemini returned empty text for structured response.",
                usage=llm_response.usage,
                finish_reason=llm_response.finish_reason,
                http_status=llm_response.http_status or 200,
                failure_category=(
                    "model_output_truncated"
                    if llm_response.finish_reason == "MAX_TOKENS"
                    else "empty_candidate_response"
                ),
                http_attempts=http_attempts,
                model=self.model,
                schema_version=schema_ver or None,
            )

        try:
            parsed_json = json.loads(cleaned_text)
        except json.JSONDecodeError as exc:
            cat = (
                "model_output_truncated"
                if llm_response.finish_reason == "MAX_TOKENS"
                else "invalid_json"
            )
            raise GeminiResponseError(
                f"Failed to parse JSON from Gemini response: {exc.msg} "
                f"(length={len(raw_text)}, finish_reason={llm_response.finish_reason}).",
                usage=llm_response.usage,
                finish_reason=llm_response.finish_reason,
                http_status=llm_response.http_status or 200,
                failure_category=cat,
                http_attempts=http_attempts,
                model=self.model,
                schema_version=schema_ver or None,
            ) from exc

        try:
            validated_instance = response_model.model_validate(parsed_json)
        except ValidationError as exc:
            diag_errors = summarize_validation_errors(exc, schema_version=str(schema_ver))
            summary_paths = ", ".join(
                f"{item['field_path']}->{item['error_category']}" for item in diag_errors[:4]
            )
            raise GeminiResponseError(
                f"Gemini structured response failed Pydantic validation: "
                f"{len(diag_errors)} error(s) [{summary_paths}]",
                usage=llm_response.usage,
                finish_reason=llm_response.finish_reason,
                http_status=llm_response.http_status or 200,
                failure_category="schema_validation_error",
                http_attempts=http_attempts,
                model=self.model,
                schema_version=schema_ver or None,
                validation_errors=diag_errors,
            ) from exc

        return validated_instance, llm_response

    async def health_check(self) -> bool:
        """Verify provider availability and basic configuration."""
        if not self.api_key or not self.api_key.strip():
            return False
        return True
