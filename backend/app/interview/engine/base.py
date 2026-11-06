"""Base interface for GrillMe interview generation and evaluation engines."""

from abc import ABC, abstractmethod

from backend.app.interview.engine.models import (
    AnswerEvaluationResult,
    ContextChunkRef,
    FinalReportResult,
    GeneratedQuestion,
)
from backend.app.interview.state import InterviewTurn


class BaseInterviewEngine(ABC):
    """Abstract base class defining the contract for question and report generation."""

    @abstractmethod
    def generate_question(
        self,
        repo_id: str,
        topic: str,
        turn_index: int,
        context_chunks: list[ContextChunkRef],
        previous_questions: list[str],
        difficulty: str = "medium",
        is_follow_up: bool = False,
        previous_answer: str | None = None,
        previous_evaluation: AnswerEvaluationResult | None = None,
    ) -> GeneratedQuestion:
        """Generate a technical question grounded in codebase context or as a follow-up."""

    @abstractmethod
    def evaluate_answer(
        self,
        question: GeneratedQuestion,
        candidate_answer: str,
        context_chunks: list[ContextChunkRef],
        turn_index: int,
        follow_up_count: int,
        max_follow_ups: int,
    ) -> AnswerEvaluationResult:
        """Evaluate a candidate's technical response against the question and code evidence."""

    @abstractmethod
    def generate_report(
        self,
        interview_id: str,
        repo_id: str,
        turns: list[InterviewTurn],
    ) -> FinalReportResult:
        """Synthesize overall scores, weak/strong topics, and recommendations."""
