"""Question generation node for the GrillMe LangGraph interview state machine."""

from typing import Any

from langchain_core.runnables.config import RunnableConfig

from backend.app.interview.engine.base import BaseInterviewEngine
from backend.app.interview.engine.mock import MockInterviewEngine
from backend.app.interview.engine.models import ContextChunkRef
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
    previous_answer = None
    if is_follow_up and state.get("turns"):
        previous_answer = state["turns"][-1].get("candidate_answer")

    turn_idx = state.get("current_turn", 0)
    topic = state.get("current_topic") or f"Component {turn_idx + 1}"

    generated_q = active_engine.generate_question(
        repo_id=state["repo_id"],
        topic=topic,
        turn_index=turn_idx,
        context_chunks=context_refs,
        previous_questions=previous_questions,
        difficulty="medium",
        is_follow_up=is_follow_up,
        previous_answer=previous_answer,
    )

    return {
        "status": "waiting_for_answer",
        "current_question": generated_q.question_text,
        "current_rubric": generated_q.rubric.model_dump(),
        "updated_at": now_iso(),
    }
