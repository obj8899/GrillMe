"""FastAPI dependencies for injecting interview services, checkpointer, and engines."""

from functools import lru_cache
from typing import Annotated

from fastapi import Depends

from backend.app.core.config import settings
from backend.app.evaluation.pipeline import EvaluationPipeline
from backend.app.interview.checkpointer import SQLiteCheckpointerManager
from backend.app.interview.engine.base import BaseInterviewEngine
from backend.app.interview.engine.mock import MockInterviewEngine
from backend.app.interview.services.interview_service import InterviewService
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


@lru_cache(maxsize=1)
def get_interview_engine() -> BaseInterviewEngine:
    """Return shared BaseInterviewEngine instance (defaults to MockInterviewEngine)."""
    return MockInterviewEngine()


@lru_cache(maxsize=1)
def get_report_synthesizer() -> BaseReportSynthesizer:
    """Return shared BaseReportSynthesizer instance."""
    return DeterministicReportSynthesizer()


def get_evaluation_pipeline(
    retrieval_service: Annotated[RetrievalService, Depends(get_retrieval_service)],
) -> EvaluationPipeline:
    """Provide EvaluationPipeline wired with the active retrieval service."""
    return EvaluationPipeline(retrieval_service=retrieval_service)


def get_interview_service(
    retrieval_service: Annotated[RetrievalService, Depends(get_retrieval_service)],
    vector_store: Annotated[VectorStore, Depends(get_vector_store)],
    checkpointer_manager: Annotated[SQLiteCheckpointerManager, Depends(get_checkpointer_manager)],
    engine: Annotated[BaseInterviewEngine, Depends(get_interview_engine)],
    pipeline: Annotated[EvaluationPipeline, Depends(get_evaluation_pipeline)],
    synthesizer: Annotated[BaseReportSynthesizer, Depends(get_report_synthesizer)],
) -> InterviewService:
    """Provide InterviewService with injected RAG, checkpointer, and engine dependencies."""
    return InterviewService(
        retrieval_service=retrieval_service,
        vector_store=vector_store,
        checkpointer_manager=checkpointer_manager,
        engine=engine,
        pipeline=pipeline,
        synthesizer=synthesizer,
    )
