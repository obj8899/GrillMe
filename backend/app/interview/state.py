"""Typed interview state definitions for the LangGraph interview state machine."""

from datetime import UTC, datetime
from typing import Any, Literal, NotRequired, TypedDict

InterviewStatus = Literal[
    "created",
    "in_progress",
    "waiting_for_answer",
    "completed",
    "cancelled",
]


class TurnContextChunk(TypedDict, total=False):
    """Context chunk retrieved from ChromaDB vector store."""

    file_path: str
    start_line: int
    end_line: int
    symbol_name: str | None
    content: str
    language: str
    score: float


class QuestionRubric(TypedDict, total=False):
    """Scoring rubric and criteria for an interview question."""

    criteria: list[str]
    key_points: list[str]
    max_score: float


class TurnEvaluation(TypedDict, total=False):
    """Evaluation breakdown for a single candidate answer."""

    technical_accuracy: float
    grounding_score: float
    depth_score: float
    overall_turn_score: float
    feedback: str
    strengths: list[str]
    weaknesses: list[str]
    needs_follow_up: bool


class InterviewTurn(TypedDict, total=False):
    """Record of a single interview turn or follow-up question."""

    turn_index: int
    topic: str
    context_chunks: list[dict[str, Any]]
    question: str
    rubric: dict[str, Any]
    candidate_answer: str | None
    evaluation: dict[str, Any] | None
    is_follow_up: bool
    follow_up_for_turn: int | None
    created_at: str
    answered_at: str | None


class InterviewState(TypedDict):
    """Complete LangGraph state schema for a GrillMe technical interview.

    All state modifications across nodes flow through this structure.
    SQLite checkpointer persists this state after each node execution and interrupt.
    """

    interview_id: str
    repo_id: str
    candidate_id: str | None
    status: InterviewStatus
    current_turn: int
    max_turns: int
    current_topic: str | None
    follow_up_count: int
    max_follow_ups: int
    current_context: list[dict[str, Any]]
    current_question: str | None
    current_rubric: dict[str, Any] | None
    latest_answer: str | None
    latest_evaluation: dict[str, Any] | None
    turns: list[InterviewTurn]
    overall_score: float | None
    summary_report: dict[str, Any] | None
    error: str | None
    created_at: str
    updated_at: str
    blueprint: NotRequired[dict[str, Any] | None]
    memory: NotRequired[dict[str, Any] | None]
    interview_stage: NotRequired[str | None]
    current_plan: NotRequired[dict[str, Any] | None]
    difficulty: NotRequired[str | None]
    interview_type: NotRequired[str | None]
    indexed_version: NotRequired[dict[str, str | None] | None]
    shadow_comparisons: NotRequired[list[dict[str, Any]] | None]


def now_iso() -> str:
    """Return the current UTC timestamp formatted as ISO-8601 string."""
    return datetime.now(UTC).isoformat()


def create_initial_interview_state(
    interview_id: str,
    repo_id: str,
    max_turns: int = 5,
    max_follow_ups: int = 2,
    candidate_id: str | None = None,
    initial_topic: str | None = None,
    blueprint: dict[str, Any] | None = None,
    memory: dict[str, Any] | None = None,
    interview_stage: str | None = None,
    current_plan: dict[str, Any] | None = None,
    difficulty: str = "medium",
    interview_type: str = "system_design",
    indexed_version: dict[str, str | None] | None = None,
) -> InterviewState:
    """Construct a clean, valid initial InterviewState dictionary.

    Args:
        interview_id: Unique interview identifier (UUID string).
        repo_id: Normalized 'owner/repo' codebase identifier.
        max_turns: Target number of primary interview turns.
        max_follow_ups: Maximum allowed follow-up questions per turn.
        candidate_id: Optional identifier for candidate or student.
        initial_topic: Optional starting architectural focus area.

    Returns:
        A fully initialized InterviewState dictionary ready for LangGraph invocation.
    """
    ts = now_iso()
    return {
        "interview_id": interview_id,
        "repo_id": repo_id.lower().strip(),
        "candidate_id": candidate_id,
        "status": "created",
        "current_turn": 0,
        "max_turns": max_turns,
        "current_topic": initial_topic,
        "follow_up_count": 0,
        "max_follow_ups": max_follow_ups,
        "current_context": [],
        "current_question": None,
        "current_rubric": None,
        "latest_answer": None,
        "latest_evaluation": None,
        "turns": [],
        "overall_score": None,
        "summary_report": None,
        "error": None,
        "created_at": ts,
        "updated_at": ts,
        "blueprint": blueprint,
        "memory": memory,
        "interview_stage": interview_stage,
        "current_plan": current_plan,
        "difficulty": difficulty,
        "interview_type": interview_type,
        "indexed_version": indexed_version,
    }
