"""Progression and routing logic for the GrillMe LangGraph interview state machine."""

from typing import Literal

from backend.app.interview.state import InterviewState


def route_progression(
    state: InterviewState,
) -> Literal["generate_question", "retrieve_context", "finalize_report"]:
    """Determine the next graph step based on follow-up status and turn limits.

    Returns:
        - 'generate_question': If a follow-up question is required for the current topic.
        - 'retrieve_context': If the turn is complete and more planned turns remain.
        - 'finalize_report': If all planned turns have been completed.
    """
    follow_up_count = state.get("follow_up_count", 0)
    if follow_up_count > 0:
        return "generate_question"

    current_turn = state.get("current_turn", 0)
    max_turns = state.get("max_turns", 5)

    if current_turn < max_turns:
        return "retrieve_context"

    return "finalize_report"
