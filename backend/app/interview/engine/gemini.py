"""Gemini-powered conversational interview engine adapter for LangGraph."""

from collections.abc import Mapping
from typing import Any

from backend.app.intelligence.blueprint import InterviewStage
from backend.app.intelligence.question_generator import (
    ConversationalQuestionGenerator,
    build_aligned_rubric,
    build_generation_context,
)
from backend.app.intelligence.question_models import (
    GeneratedQuestionPayload,
    GenerationMetrics,
)
from backend.app.interview.engine.base import BaseInterviewEngine
from backend.app.interview.engine.mock import MockInterviewEngine
from backend.app.interview.engine.models import (
    AnswerEvaluationResult,
    ContextChunkRef,
    FinalReportResult,
    GeneratedQuestion,
)
from backend.app.interview.state import InterviewTurn
from backend.app.llm.base import BaseLLMProvider


class GeminiInterviewEngine(BaseInterviewEngine):
    """Adaptive conversational interview engine powered by Phase 7C plans and Gemini.

    Responsibilities are strictly bounded to conversational question generation, rubric
    alignment, and safe fallback. Evaluation and reporting preserve Phase 4/5 pipelines.
    """

    def __init__(
        self,
        llm_provider: BaseLLMProvider | None,
        question_generator: ConversationalQuestionGenerator | None = None,
        fallback_evaluator: BaseInterviewEngine | None = None,
    ) -> None:
        self.llm_provider = llm_provider
        self.question_generator = question_generator or ConversationalQuestionGenerator(
            llm_provider=llm_provider
        )
        self._fallback_evaluator = fallback_evaluator or MockInterviewEngine()

    def generate_from_state(
        self,
        state: Mapping[str, Any],
    ) -> tuple[GeneratedQuestion, GeneratedQuestionPayload, GenerationMetrics]:
        """Generate an aligned GeneratedQuestion using full Phase 7C state and memory."""
        ctx, blueprint = build_generation_context(dict(state))
        payload, metrics = self.question_generator.generate(ctx, blueprint=blueprint)
        rubric, code_refs = build_aligned_rubric(ctx, payload)

        if ctx.is_follow_up:
            q_type = "follow_up"
        elif ctx.stage == InterviewStage.IMPLEMENTATION_INVESTIGATION:
            q_type = "implementation"
        else:
            q_type = "architecture"

        question = GeneratedQuestion(
            question_text=payload.question_text,
            topic=str(state.get("current_topic") or ctx.concept_name),
            difficulty=ctx.difficulty,
            question_type=q_type,
            code_references=code_refs,
            rubric=rubric,
            is_follow_up=ctx.is_follow_up,
            follow_up_for_turn=ctx.current_turn if ctx.is_follow_up else None,
        )
        return question, payload, metrics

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
        """Backward-compatible BaseInterviewEngine entry point."""
        synthetic_turns: list[dict[str, Any]] = []
        for idx, prev_q in enumerate(previous_questions):
            synthetic_turns.append(
                {
                    "turn_index": idx,
                    "topic": topic,
                    "question": prev_q,
                    "candidate_answer": (
                        previous_answer if idx == len(previous_questions) - 1 else ""
                    ),
                    "is_follow_up": False,
                }
            )
        synthetic_state: dict[str, Any] = {
            "repo_id": repo_id,
            "current_topic": topic,
            "current_turn": turn_index,
            "max_turns": max(turn_index + 1, 5),
            "follow_up_count": 1 if is_follow_up else 0,
            "difficulty": difficulty,
            "current_context": [c.model_dump() for c in context_chunks],
            "turns": synthetic_turns,
            "latest_evaluation": (
                previous_evaluation.model_dump() if previous_evaluation is not None else None
            ),
        }
        question, _, _ = self.generate_from_state(synthetic_state)
        return question

    def evaluate_answer(
        self,
        question: GeneratedQuestion,
        candidate_answer: str,
        context_chunks: list[ContextChunkRef],
        turn_index: int,
        follow_up_count: int,
        max_follow_ups: int,
    ) -> AnswerEvaluationResult:
        """Delegate fallback evaluation to preserve Phase 4 evaluation contracts."""
        return self._fallback_evaluator.evaluate_answer(
            question=question,
            candidate_answer=candidate_answer,
            context_chunks=context_chunks,
            turn_index=turn_index,
            follow_up_count=follow_up_count,
            max_follow_ups=max_follow_ups,
        )

    def generate_report(
        self,
        interview_id: str,
        repo_id: str,
        turns: list[InterviewTurn],
    ) -> FinalReportResult:
        """Delegate fallback report generation to preserve Phase 5 reporting contracts."""
        return self._fallback_evaluator.generate_report(
            interview_id=interview_id,
            repo_id=repo_id,
            turns=turns,
        )
