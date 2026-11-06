"""Answer evaluation node for the GrillMe LangGraph interview state machine."""

from typing import Any

from langchain_core.runnables.config import RunnableConfig

from backend.app.interview.engine.base import BaseInterviewEngine
from backend.app.interview.engine.mock import MockInterviewEngine
from backend.app.interview.engine.models import (
    ContextChunkRef,
    EvaluationRubric,
    GeneratedQuestion,
)
from backend.app.interview.exceptions import InvalidAnswerError
from backend.app.interview.state import (
    InterviewState,
    InterviewTurn,
    now_iso,
)


def node_evaluate_answer(
    state: InterviewState,
    config: RunnableConfig | None = None,
    engine: BaseInterviewEngine | None = None,
) -> dict[str, Any]:
    """Score candidate answer against question, rubric, and code evidence.

    Appends turn record to state['turns'], enforces max_follow_ups, and updates
    progression state deterministically.
    """
    candidate_answer = state.get("latest_answer")
    if not candidate_answer or not candidate_answer.strip():
        raise InvalidAnswerError("Candidate answer cannot be evaluated because it is empty.")

    active_engine = engine or MockInterviewEngine()
    if config:
        cfg_engine = config.get("configurable", {}).get("engine")
        if isinstance(cfg_engine, BaseInterviewEngine):
            active_engine = cfg_engine

    # Convert context dicts to ContextChunkRef models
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

    raw_rubric = state.get("current_rubric") or {}
    rubric = EvaluationRubric(
        criteria=raw_rubric.get("criteria", []),
        key_points=raw_rubric.get("key_points", []),
        max_score=float(raw_rubric.get("max_score", 10.0)),
    )

    current_turn = state.get("current_turn", 0)
    topic = state.get("current_topic") or "General"
    is_follow_up = state.get("follow_up_count", 0) > 0

    reconstructed_q = GeneratedQuestion(
        question_text=state.get("current_question") or "",
        topic=topic,
        difficulty="medium",
        question_type="follow_up" if is_follow_up else "architecture",
        code_references=context_refs,
        rubric=rubric,
        is_follow_up=is_follow_up,
        follow_up_for_turn=current_turn if is_follow_up else None,
    )

    follow_up_count = state.get("follow_up_count", 0)
    max_follow_ups = state.get("max_follow_ups", 2)

    evaluation = active_engine.evaluate_answer(
        question=reconstructed_q,
        candidate_answer=candidate_answer,
        context_chunks=context_refs,
        turn_index=current_turn,
        follow_up_count=follow_up_count,
        max_follow_ups=max_follow_ups,
    )

    turn_record: InterviewTurn = {
        "turn_index": current_turn,
        "topic": topic,
        "context_chunks": list(state.get("current_context", [])),
        "question": state.get("current_question") or "",
        "rubric": state.get("current_rubric") or {},
        "candidate_answer": candidate_answer,
        "evaluation": evaluation.model_dump(),
        "is_follow_up": is_follow_up,
        "follow_up_for_turn": current_turn if is_follow_up else None,
        "created_at": state.get("updated_at") or now_iso(),
        "answered_at": now_iso(),
    }

    updated_turns = list(state.get("turns", []))
    updated_turns.append(turn_record)

    # Determine next progression state
    if evaluation.should_follow_up and (follow_up_count < max_follow_ups):
        next_follow_up_count = follow_up_count + 1
        next_turn_idx = current_turn
        next_topic = topic
    else:
        next_follow_up_count = 0
        next_turn_idx = current_turn + 1
        next_topic = None

    return {
        "turns": updated_turns,
        "latest_evaluation": evaluation.model_dump(),
        "current_turn": next_turn_idx,
        "follow_up_count": next_follow_up_count,
        "current_topic": next_topic,
        "current_question": None,
        "latest_answer": None,
        "updated_at": now_iso(),
    }
