"""FastAPI dependencies for injecting interview services, checkpointer, and engines."""

from functools import lru_cache
from typing import Annotated

from fastapi import Depends

from backend.app.core.config import settings
from backend.app.evaluation.models import EvaluationMode
from backend.app.evaluation.pipeline import EvaluationPipeline
from backend.app.evaluation.semantic_judge import (
    GeminiSemanticJudge,
    ProviderAvailabilityGuard,
    resolve_evaluation_mode,
)
from backend.app.intelligence.cache import ProfileCache
from backend.app.intelligence.dependencies import get_llm_provider, get_profile_cache
from backend.app.interview.checkpointer import SQLiteCheckpointerManager
from backend.app.interview.engine.base import BaseInterviewEngine
from backend.app.interview.engine.gemini import GeminiInterviewEngine
from backend.app.interview.engine.mock import MockInterviewEngine
from backend.app.interview.services.interview_service import InterviewService
from backend.app.llm.base import BaseLLMProvider
from backend.app.llm.gemini import GeminiLLMProvider
from backend.app.rag.dependencies import get_retrieval_service, get_vector_store
from backend.app.rag.services.retrieval_service import RetrievalService
from backend.app.rag.vector_store.base import VectorStore
from backend.app.reporting.synthesizer import (
    BaseReportSynthesizer,
    DeterministicReportSynthesizer,
)


@lru_cache(maxsize=1)
def get_checkpointer_manager() -> SQLiteCheckpointerManager:
    """Return shared SQLiteCheckpointerManager instance."""
    return SQLiteCheckpointerManager(db_path=settings.checkpoint_db_path)


def get_interview_engine(
    llm_provider: Annotated[BaseLLMProvider, Depends(get_llm_provider)],
) -> BaseInterviewEngine:
    """Return configured BaseInterviewEngine (GeminiInterviewEngine when active, else Mock)."""
    mode = settings.interview_engine_mode.strip().lower()
    if mode == "mock":
        return MockInterviewEngine()
    if mode == "gemini":
        return GeminiInterviewEngine(llm_provider=llm_provider)

    # 'auto' mode: activate Gemini when API key is configured or a custom provider is injected
    is_configured = not isinstance(llm_provider, GeminiLLMProvider) or bool(
        llm_provider.api_key and llm_provider.api_key.strip()
    )
    if is_configured:
        return GeminiInterviewEngine(llm_provider=llm_provider)
    return MockInterviewEngine()


@lru_cache(maxsize=1)
def get_report_synthesizer() -> BaseReportSynthesizer:
    """Return shared BaseReportSynthesizer instance."""
    return DeterministicReportSynthesizer()


@lru_cache(maxsize=1)
def get_shadow_availability_guard() -> ProviderAvailabilityGuard:
    """Return shared cooldown guard scoped strictly to optional shadow semantic checks."""
    return ProviderAvailabilityGuard(failure_threshold=3, cooldown_seconds=60.0)


def get_evaluation_pipeline(
    retrieval_service: Annotated[RetrievalService, Depends(get_retrieval_service)],
    llm_provider: Annotated[BaseLLMProvider, Depends(get_llm_provider)],
) -> EvaluationPipeline:
    """Provide EvaluationPipeline wired with retrieval and optional shadow semantic judge."""
    mode = resolve_evaluation_mode()
    semantic_judge = (
        GeminiSemanticJudge(
            llm_provider=llm_provider,
            availability_guard=get_shadow_availability_guard(),
        )
        if mode == EvaluationMode.SHADOW
        else None
    )
    return EvaluationPipeline(
        retrieval_service=retrieval_service,
        semantic_judge=semantic_judge,
        evaluation_mode=mode,
        routing_policy=settings.semantic_evaluation_routing_policy,
    )


def get_interview_service(
    retrieval_service: Annotated[RetrievalService, Depends(get_retrieval_service)],
    vector_store: Annotated[VectorStore, Depends(get_vector_store)],
    checkpointer_manager: Annotated[SQLiteCheckpointerManager, Depends(get_checkpointer_manager)],
    engine: Annotated[BaseInterviewEngine, Depends(get_interview_engine)],
    pipeline: Annotated[EvaluationPipeline, Depends(get_evaluation_pipeline)],
    synthesizer: Annotated[BaseReportSynthesizer, Depends(get_report_synthesizer)],
    profile_cache: Annotated[ProfileCache, Depends(get_profile_cache)],
) -> InterviewService:
    """Provide InterviewService with injected RAG, checkpointer, and engine dependencies."""
    return InterviewService(
        retrieval_service=retrieval_service,
        vector_store=vector_store,
        checkpointer_manager=checkpointer_manager,
        engine=engine,
        pipeline=pipeline,
        synthesizer=synthesizer,
        profile_cache=profile_cache,
    )
