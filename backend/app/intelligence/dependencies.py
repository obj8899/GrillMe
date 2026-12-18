"""FastAPI dependencies and factory functions for intelligence agents and LLM providers."""

from functools import lru_cache
from typing import Annotated

from fastapi import Depends

from backend.app.core.config import settings
from backend.app.intelligence.cache import ProfileCache
from backend.app.intelligence.repository_understanding import RepositoryUnderstandingAgent
from backend.app.llm.base import BaseLLMProvider
from backend.app.llm.gemini import GeminiLLMProvider


@lru_cache(maxsize=1)
def get_llm_provider() -> BaseLLMProvider:
    """Return shared BaseLLMProvider instance configured with application settings."""
    return GeminiLLMProvider(
        api_key=settings.gemini_api_key,
        model=settings.gemini_model,
        timeout=settings.gemini_timeout_seconds,
        max_retries=settings.gemini_max_retries,
    )


@lru_cache(maxsize=1)
def get_profile_cache() -> ProfileCache:
    """Return shared ProfileCache instance."""
    return ProfileCache(cache_dir=settings.knowledge_profile_cache_dir)


def get_repository_understanding_agent(
    llm_provider: Annotated[BaseLLMProvider, Depends(get_llm_provider)],
    cache: Annotated[ProfileCache, Depends(get_profile_cache)],
) -> RepositoryUnderstandingAgent:
    """Provide RepositoryUnderstandingAgent with injected LLM provider and cache."""
    return RepositoryUnderstandingAgent(
        llm_provider=llm_provider,
        cache=cache,
    )
