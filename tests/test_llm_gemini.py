"""Unit tests for the centralized Gemini LLM Provider."""

from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from pydantic import BaseModel

from backend.app.llm.exceptions import (
    GeminiAPIError,
    GeminiAuthError,
    GeminiConfigError,
    GeminiQuotaExceededError,
    GeminiResponseError,
    GeminiTimeoutError,
)
from backend.app.llm.gemini import GeminiLLMProvider, mask_api_key
from backend.app.llm.models import LLMRequest


class SampleSchema(BaseModel):
    title: str
    items: list[str]
    score: float


def make_mock_gemini_response(
    status_code: int = 200,
    text_content: str = "Test response from Gemini",
    prompt_tokens: int = 10,
    candidates_tokens: int = 20,
    total_tokens: int = 30,
    finish_reason: str = "STOP",
    raw_json: dict[str, Any] | None = None,
) -> httpx.Response:
    """Build a mock httpx.Response simulating Gemini API v1beta output."""
    if raw_json is not None:
        body = raw_json
    else:
        body = {
            "candidates": [
                {
                    "content": {
                        "parts": [{"text": text_content}],
                        "role": "model",
                    },
                    "finishReason": finish_reason,
                    "index": 0,
                }
            ],
            "usageMetadata": {
                "promptTokenCount": prompt_tokens,
                "candidatesTokenCount": candidates_tokens,
                "totalTokenCount": total_tokens,
            },
        }

    return httpx.Response(
        status_code=status_code,
        json=body,
        request=httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/test"),
    )


# ---------------------------------------------------------------------------
# Key Handling & Initialization Tests
# ---------------------------------------------------------------------------
def test_init_with_key_and_without_key() -> None:
    """Verify provider initialization handles explicit and default settings."""
    provider_with_key = GeminiLLMProvider(api_key="AIzaSyTestKey12345")
    assert provider_with_key.api_key == "AIzaSyTestKey12345"
    assert provider_with_key.model == "gemini-2.5-flash"

    provider_empty = GeminiLLMProvider(api_key="")
    assert provider_empty.api_key == ""


def test_key_masking() -> None:
    """Verify raw API tokens are never leaked in logs, strings, or repr."""
    assert mask_api_key(None) == "<none>"
    assert mask_api_key("") == "<none>"
    assert mask_api_key("12345") == "********"
    assert mask_api_key("AIzaSyVerySecret12345") == "AIza...2345"

    provider = GeminiLLMProvider(api_key="AIzaSySuperSecretKey999")
    repr_str = repr(provider)
    assert "AIzaSySuperSecretKey999" not in repr_str
    assert "AIza...y999" in repr_str


@pytest.mark.anyio
async def test_missing_key_raises_actionable_error() -> None:
    """Verify invoking generation without configured key raises GeminiConfigError."""
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    provider = GeminiLLMProvider(api_key=None, client=mock_client)
    req = LLMRequest(prompt="Hello")

    with pytest.raises(GeminiConfigError) as exc_info:
        await provider.generate_text(req)

    assert "GEMINI_API_KEY is not configured" in str(exc_info.value)
    assert "Set GEMINI_API_KEY in your environment or .env" in str(exc_info.value)

    with pytest.raises(GeminiConfigError):
        await provider.generate_structured(req, SampleSchema)

    assert mock_client.post.call_count == 0


# ---------------------------------------------------------------------------
# Text & Structured Generation Tests
# ---------------------------------------------------------------------------
@pytest.mark.anyio
async def test_generate_text_success() -> None:
    """Verify successful text generation and usage metadata extraction."""
    mock_resp = make_mock_gemini_response(
        text_content="Clean architecture explanation",
        prompt_tokens=15,
        candidates_tokens=45,
        total_tokens=60,
    )

    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.post = AsyncMock(return_value=mock_resp)

    provider = GeminiLLMProvider(
        api_key="AIzaSyValidKey12345",
        client=mock_client,
    )

    req = LLMRequest(
        prompt="Explain system architecture",
        system_instruction="You are an expert",
        temperature=0.3,
    )

    response = await provider.generate_text(req)

    assert response.text == "Clean architecture explanation"
    assert response.usage.prompt_tokens == 15
    assert response.usage.completion_tokens == 45
    assert response.usage.total_tokens == 60
    assert response.finish_reason == "STOP"

    # Verify x-goog-api-key header was used and key is NOT in URL
    call_args = mock_client.post.call_args
    assert call_args is not None
    headers = call_args[1].get("headers", {})
    assert headers.get("x-goog-api-key") == "AIzaSyValidKey12345"
    url = str(call_args[0][0])
    assert "AIzaSyValidKey12345" not in url


@pytest.mark.anyio
async def test_generate_structured_success() -> None:
    """Verify structured Pydantic response parsing from valid JSON."""
    json_text = '{"title": "Test Title", "items": ["a", "b"], "score": 9.5}'
    mock_resp = make_mock_gemini_response(text_content=json_text)

    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.post = AsyncMock(return_value=mock_resp)

    provider = GeminiLLMProvider(api_key="AIzaSyValidKey12345", client=mock_client)
    req = LLMRequest(prompt="Produce structured data")

    result, resp = await provider.generate_structured(req, SampleSchema)

    assert isinstance(result, SampleSchema)
    assert result.title == "Test Title"
    assert result.items == ["a", "b"]
    assert result.score == 9.5
    assert resp.text == json_text


@pytest.mark.anyio
async def test_generate_structured_strips_markdown_fences() -> None:
    """Verify structured response handles markdown code fences gracefully."""
    fenced_text = '```json\n{"title": "Fenced", "items": ["x"], "score": 5.0}\n```'
    mock_resp = make_mock_gemini_response(text_content=fenced_text)

    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.post = AsyncMock(return_value=mock_resp)

    provider = GeminiLLMProvider(api_key="AIzaSyValidKey12345", client=mock_client)
    req = LLMRequest(prompt="Produce fenced data")

    result, _ = await provider.generate_structured(req, SampleSchema)

    assert result.title == "Fenced"
    assert result.score == 5.0


@pytest.mark.anyio
async def test_generate_structured_malformed_json_raises() -> None:
    """Verify unparseable JSON raises GeminiResponseError with context."""
    mock_resp = make_mock_gemini_response(text_content="Not valid JSON at all")

    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.post = AsyncMock(return_value=mock_resp)

    provider = GeminiLLMProvider(api_key="AIzaSyValidKey12345", client=mock_client)
    req = LLMRequest(prompt="Produce data")

    with pytest.raises(GeminiResponseError) as exc_info:
        await provider.generate_structured(req, SampleSchema)

    assert "Failed to parse JSON" in str(exc_info.value)


@pytest.mark.anyio
async def test_generate_structured_schema_mismatch_raises() -> None:
    """Verify response missing required fields raises GeminiResponseError."""
    # Missing 'score' and 'items'
    mock_resp = make_mock_gemini_response(text_content='{"title": "Incomplete"}')

    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.post = AsyncMock(return_value=mock_resp)

    provider = GeminiLLMProvider(api_key="AIzaSyValidKey12345", client=mock_client)
    req = LLMRequest(prompt="Produce data")

    with pytest.raises(GeminiResponseError) as exc_info:
        await provider.generate_structured(req, SampleSchema)

    assert "failed Pydantic validation" in str(exc_info.value)


@pytest.mark.anyio
async def test_generate_blocked_safety_response() -> None:
    """Verify blocked generation raises GeminiResponseError with block reason."""
    raw_payload = {
        "candidates": [],
        "promptFeedback": {"blockReason": "SAFETY"},
    }
    mock_resp = make_mock_gemini_response(raw_json=raw_payload)

    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.post = AsyncMock(return_value=mock_resp)

    provider = GeminiLLMProvider(api_key="AIzaSyValidKey12345", client=mock_client)
    req = LLMRequest(prompt="Potentially unsafe prompt")

    with pytest.raises(GeminiResponseError) as exc_info:
        await provider.generate_text(req)

    assert "blocked by provider: SAFETY" in str(exc_info.value)


# ---------------------------------------------------------------------------
# Error Handling & Retry Tests
# ---------------------------------------------------------------------------
@pytest.mark.anyio
async def test_auth_error_401_fails_fast_without_retries() -> None:
    """Verify HTTP 401 raises GeminiAuthError immediately without retrying."""
    mock_resp = httpx.Response(
        status_code=401,
        text="API key invalid: AIzaSySecretKey",
        request=httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/test"),
    )

    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.post = AsyncMock(return_value=mock_resp)

    provider = GeminiLLMProvider(
        api_key="AIzaSySecretKey",
        client=mock_client,
        max_retries=3,
    )

    with pytest.raises(GeminiAuthError) as exc_info:
        await provider.generate_text(LLMRequest(prompt="test"))

    # Exactly 1 call, no retries
    assert mock_client.post.call_count == 1
    # Secret key should be masked in the error message
    assert "AIzaSySecretKey" not in str(exc_info.value)
    assert "AIza...tKey" in str(exc_info.value)


@pytest.mark.anyio
async def test_quota_exceeded_429_retries_and_raises() -> None:
    """Verify HTTP 429 retries max_retries times before raising GeminiQuotaExceededError."""
    mock_resp = httpx.Response(
        status_code=429,
        text="RESOURCE_EXHAUSTED",
        request=httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/test"),
    )

    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.post = AsyncMock(return_value=mock_resp)

    provider = GeminiLLMProvider(
        api_key="AIzaSyValidKey12345",
        client=mock_client,
        max_retries=2,
    )

    with patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
        with pytest.raises(GeminiQuotaExceededError):
            await provider.generate_text(LLMRequest(prompt="test"))

        # Initial call + 2 retries = 3 calls
        assert mock_client.post.call_count == 3
        assert mock_sleep.call_count == 2


@pytest.mark.anyio
async def test_transient_500_retries_and_succeeds() -> None:
    """Verify transient 500 error retries and successfully returns on subsequent attempt."""
    mock_err = httpx.Response(
        status_code=500,
        text="Internal Server Error",
        request=httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/test"),
    )
    mock_ok = make_mock_gemini_response(text_content="Recovered after 500")

    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.post = AsyncMock(side_effect=[mock_err, mock_ok])

    provider = GeminiLLMProvider(
        api_key="AIzaSyValidKey12345",
        client=mock_client,
        max_retries=2,
    )

    with patch("asyncio.sleep", new_callable=AsyncMock):
        response = await provider.generate_text(LLMRequest(prompt="test"))

    assert response.text == "Recovered after 500"
    assert mock_client.post.call_count == 2


@pytest.mark.anyio
async def test_server_error_500_exhausts_retries_and_raises() -> None:
    """Verify persistent 500 server error raises GeminiAPIError after max_retries."""
    mock_err = httpx.Response(
        status_code=500,
        text="Internal Server Error",
        request=httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/test"),
    )

    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.post = AsyncMock(return_value=mock_err)

    provider = GeminiLLMProvider(
        api_key="AIzaSyValidKey12345",
        client=mock_client,
        max_retries=2,
    )

    with patch("asyncio.sleep", new_callable=AsyncMock):
        with pytest.raises(GeminiAPIError) as exc_info:
            await provider.generate_text(LLMRequest(prompt="test"))

    assert exc_info.value.status_code == 500
    assert mock_client.post.call_count == 3


@pytest.mark.anyio
async def test_timeout_retries_and_raises_gemini_timeout_error() -> None:
    """Verify timeout exceptions retry and eventually raise GeminiTimeoutError."""
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.post = AsyncMock(side_effect=httpx.TimeoutException("Read timed out"))

    provider = GeminiLLMProvider(
        api_key="AIzaSyValidKey12345",
        client=mock_client,
        max_retries=1,
        timeout=10.0,
    )

    with patch("asyncio.sleep", new_callable=AsyncMock):
        with pytest.raises(GeminiTimeoutError) as exc_info:
            await provider.generate_text(LLMRequest(prompt="test"))

    assert "timed out after 10.0s" in str(exc_info.value)
    assert mock_client.post.call_count == 2


# ---------------------------------------------------------------------------
# Health Check Tests
# ---------------------------------------------------------------------------
@pytest.mark.anyio
async def test_health_check() -> None:
    """Verify health check returns True only when API key is present."""
    provider_with_key = GeminiLLMProvider(api_key="AIzaSyTestKey")
    assert await provider_with_key.health_check() is True

    provider_without_key = GeminiLLMProvider(api_key=None)
    assert await provider_without_key.health_check() is False


def test_sanitize_gemini_schema_inlines_defs_and_strips_unsupported_keys() -> None:
    """Nested Pydantic $defs/$ref, title, default, and bounds are sanitized for Gemini REST."""
    from backend.app.intelligence.models import RepositoryKnowledgeProfile
    from backend.app.intelligence.question_models import GeneratedQuestionPayload
    from backend.app.llm.gemini import _sanitize_gemini_schema

    for model_cls in (RepositoryKnowledgeProfile, GeneratedQuestionPayload):
        sanitized = _sanitize_gemini_schema(model_cls.model_json_schema())
        dumped = str(sanitized)
        assert "$defs" not in dumped
        assert "$ref" not in dumped
        assert "additionalProperties" not in dumped
        assert "minLength" not in dumped
        assert "maxLength" not in dumped
        assert "'title'" not in dumped
        assert "'default'" not in dumped
        assert sanitized["type"] == "object"
        assert "properties" in sanitized
