"""Question generation node for the GrillMe LangGraph interview state machine."""

from typing import Any

from langchain_core.runnables.config import RunnableConfig

from backend.app.evaluation.models import EnhancedEvaluationResult
from backend.app.intelligence.blueprint import InterviewBlueprint
from backend.app.intelligence.memory import resolve_question_concept_alignment
from backend.app.interview.engine.base import BaseInterviewEngine
from backend.app.interview.engine.mock import MockInterviewEngine
from backend.app.interview.engine.models import (
    AnswerEvaluationResult,
    ContextChunkRef,
)
from backend.app.interview.state import InterviewState, now_iso


def node_generate_question(
    state: InterviewState,
    config: RunnableConfig | None = None,
    engine: BaseInterviewEngine | None = None,
) -> dict[str, Any]:
    """Formulate an interview question grounded in repository context or follow up.

    Uses BaseInterviewEngine abstraction (defaults to MockInterviewEngine for offline tests).
    Transitions graph status to 'waiting_for_answer'.
    """
    active_engine = engine or MockInterviewEngine()
    if config:
        cfg_engine = config.get("configurable", {}).get("engine")
        if isinstance(cfg_engine, BaseInterviewEngine):
            active_engine = cfg_engine

    # Convert current_context dicts to ContextChunkRef models
    context_refs: list[ContextChunkRef] = []
    for c in state.get("current_context", []):
        try:
            context_refs.append(
                ContextChunkRef(
                    file_path=c.get("file_path", "unknown"),
                    start_line=c.get("start_line"),
                    end_line=c.get("end_line"),
                    symbol_name=c.get("symbol_name"),
                    content=c.get("content", ""),
                    language=c.get("language", "text"),
                    score=float(c.get("score", 0.0)),
                )
            )
        except Exception:
            continue

    # History of asked questions to prevent duplicates
    previous_questions: list[str] = [
        str(t["question"]) for t in state.get("turns", []) if t.get("question")
    ]

    is_follow_up = state.get("follow_up_count", 0) > 0
    previous_answer: str | None = None
    previous_evaluation: AnswerEvaluationResult | None = None

    if is_follow_up and state.get("turns"):
        last_turn = state["turns"][-1]
        previous_answer = last_turn.get("candidate_answer")
        raw_eval = last_turn.get("evaluation") or state.get("latest_evaluation")
        if raw_eval and isinstance(raw_eval, dict):
            try:
                previous_evaluation = EnhancedEvaluationResult.model_validate(raw_eval)
            except Exception:
                try:
                    previous_evaluation = AnswerEvaluationResult.model_validate(raw_eval)
                except Exception:
                    previous_evaluation = None

    turn_idx = state.get("current_turn", 0)
    topic = state.get("current_topic") or f"Component {turn_idx + 1}"
    difficulty = str(state.get("difficulty") or "medium")

    if hasattr(active_engine, "generate_from_state"):
        generated_q, _, _ = active_engine.generate_from_state(state)
    else:
        generated_q = active_engine.generate_question(
            repo_id=state["repo_id"],
            topic=topic,
            turn_index=turn_idx,
            context_chunks=context_refs,
            previous_questions=previous_questions,
            difficulty=difficulty,
            is_follow_up=is_follow_up,
            previous_answer=previous_answer,
            previous_evaluation=previous_evaluation,
        )

    result: dict[str, Any] = {
        "status": "waiting_for_answer",
        "current_question": generated_q.question_text,
        "current_rubric": generated_q.rubric.model_dump(),
        "updated_at": now_iso(),
    }

    raw_bp = state.get("blueprint")
    raw_plan = state.get("current_plan")
    if isinstance(raw_bp, dict) and raw_bp and isinstance(raw_plan, dict):
        try:
            blueprint = InterviewBlueprint.model_validate(raw_bp)
            planned_cid = raw_plan.get("concept_id")
            actual_cid, alignment = resolve_question_concept_alignment(
                blueprint=blueprint,
                planned_concept_id=str(planned_cid) if planned_cid else None,
                question_text=generated_q.question_text,
                topic=generated_q.topic,
            )
            updated_plan = dict(raw_plan)
            updated_plan["actual_concept_id"] = actual_cid
            updated_plan["question_alignment"] = alignment
            result["current_plan"] = updated_plan
        except Exception:
            pass

    return result
