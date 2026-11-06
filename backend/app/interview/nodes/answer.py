"""Candidate answer interrupt node for the GrillMe LangGraph state machine."""

from typing import Any

from langchain_core.runnables.config import RunnableConfig
from langgraph.types import interrupt

from backend.app.interview.exceptions import InvalidAnswerError
from backend.app.interview.state import InterviewState, now_iso


def node_await_answer(
    state: InterviewState,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Pause graph execution and await candidate answer via LangGraph interrupt().

    When resumed via Command(resume=candidate_answer), validates that candidate_answer
    is non-empty and stores it in state['latest_answer'].
    """
    payload = {
        "type": "await_answer",
        "interview_id": state["interview_id"],
        "turn_index": state.get("current_turn", 0),
        "question": state.get("current_question"),
        "is_follow_up": state.get("follow_up_count", 0) > 0,
    }

    raw_answer = interrupt(payload)

    if raw_answer is None or not str(raw_answer).strip():
        raise InvalidAnswerError("Candidate answer cannot be empty or purely whitespace.")

    return {
        "latest_answer": str(raw_answer).strip(),
        "status": "in_progress",
        "updated_at": now_iso(),
    }
