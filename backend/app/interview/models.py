"""Pydantic schemas for the GrillMe interview API and orchestration contracts."""

from typing import Any

from pydantic import BaseModel, Field, model_validator

from backend.app.interview.state import InterviewState, InterviewStatus


class CreateInterviewRequest(BaseModel):
    """Request payload to initiate a new repository-grounded interview."""

    repo_id: str | None = Field(
        default=None,
        description="Canonical 'owner/repo' identifier for the indexed repository.",
        examples=["octocat/hello-world"],
    )
    repo_url: str | None = Field(
        default=None,
        description="Full public GitHub URL of the repository.",
        examples=["https://github.com/octocat/hello-world"],
    )
    interview_type: str = Field(
        default="system_design",
        description="Interview track: system_design, architecture, codebase_walkthrough",
    )
    difficulty: str = Field(
        default="medium",
        description="Target question difficulty: junior, medium, senior",
    )
    max_turns: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Total number of main interview turns (questions) to conduct.",
    )
    planned_questions: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description="Alias for max_turns (number of planned questions).",
    )
    max_follow_ups: int = Field(
        default=2,
        ge=0,
        le=5,
        description="Maximum allowed follow-up questions per turn.",
    )
    candidate_id: str | None = Field(
        default=None,
        description="Optional identifier or username for the candidate.",
    )
    initial_topic: str | None = Field(
        default=None,
        description="Optional initial topic or component to focus the interview on.",
    )

    @model_validator(mode="before")
    @classmethod
    def handle_planned_questions_alias(cls, data: Any) -> Any:
        """Allow 'planned_questions' to set 'max_turns' seamlessly."""
        if isinstance(data, dict):
            if "planned_questions" in data and "max_turns" not in data:
                data["max_turns"] = data["planned_questions"]
        return data

    @model_validator(mode="after")
    def validate_repo_identifier(self) -> "CreateInterviewRequest":
        """Ensure that at least one valid repository identifier is supplied."""
        has_repo_id = bool(self.repo_id and self.repo_id.strip())
        has_repo_url = bool(self.repo_url and self.repo_url.strip())
        if not has_repo_id and not has_repo_url:
            raise ValueError(
                "Either 'repo_id' or 'repo_url' must be provided to create an interview."
            )
        return self


class AnswerRequest(BaseModel):
    """Payload submitted by candidate when answering the current question."""

    answer: str = Field(
        ...,
        min_length=1,
        max_length=20000,
        description="Candidate's technical response to the current question.",
    )


class TurnResponse(BaseModel):
    """Public summary of a single completed or active interview turn."""

    turn_index: int
    topic: str
    question: str
    candidate_answer: str | None = None
    score: float | None = None
    feedback: str | None = None
    evaluation: dict[str, Any] | None = None
    is_follow_up: bool = False


class InterviewResponse(BaseModel):
    """Public representation of an interview session and its progression state."""

    interview_id: str
    repo_id: str
    status: InterviewStatus
    current_turn: int
    max_turns: int
    total_turns: int
    current_topic: str | None = None
    current_question: str | None = None
    turns: list[TurnResponse] = Field(default_factory=list)
    latest_evaluation: dict[str, Any] | None = None
    final_report: dict[str, Any] | None = None
    overall_score: float | None = None
    created_at: str
    updated_at: str

    @classmethod
    def from_state(cls, state: InterviewState | dict[str, Any]) -> "InterviewResponse":
        """Convert internal LangGraph InterviewState dictionary to an InterviewResponse schema."""
        turns: list[TurnResponse] = []
        for t in state.get("turns", []):
            eval_data = t.get("evaluation") or {}
            score = eval_data.get("overall_score")
            if score is None:
                score = eval_data.get("overall_turn_score")
            feedback = eval_data.get("feedback")
            turns.append(
                TurnResponse(
                    turn_index=t.get("turn_index", 0),
                    topic=t.get("topic", "General"),
                    question=t.get("question", ""),
                    candidate_answer=t.get("candidate_answer"),
                    score=score,
                    feedback=feedback,
                    evaluation=eval_data if eval_data else None,
                    is_follow_up=t.get("is_follow_up", False),
                )
            )

        max_turns = state.get("max_turns", 5)
        return cls(
            interview_id=state["interview_id"],
            repo_id=state["repo_id"],
            status=state["status"],
            current_turn=state.get("current_turn", 0),
            max_turns=max_turns,
            total_turns=max_turns,
            current_topic=state.get("current_topic"),
            current_question=state.get("current_question"),
            turns=turns,
            latest_evaluation=state.get("latest_evaluation"),
            final_report=state.get("summary_report"),
            overall_score=state.get("overall_score"),
            created_at=state["created_at"],
            updated_at=state["updated_at"],
        )
