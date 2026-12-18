"""Typed schemas for Phase 7D conversational interview question generation."""

from typing import Literal

from pydantic import BaseModel, Field

from backend.app.intelligence.blueprint import InterviewStage
from backend.app.intelligence.coverage import ConceptStatus, UnderstandingStatus
from backend.app.intelligence.diversity import InvestigationAngle

FollowUpType = Literal[
    "none",
    "clarification",
    "unsupported_claim",
    "contradiction",
    "deeper_implication",
]


class BoundedEvidenceItem(BaseModel):
    """Size-bounded repository evidence chunk exposed to question generation."""

    evidence_id: str = Field(..., description="Short identifier such as 'ev_1'")
    file_path: str
    start_line: int | None = None
    end_line: int | None = None
    symbol_name: str | None = None
    language: str = "text"
    snippet: str = ""
    score: float = 0.0


class BoundedTurnSummary(BaseModel):
    """Compact summary of an earlier interview turn for conversational continuity."""

    turn_index: int
    stage: str
    concept_id: str
    topic: str
    question: str
    candidate_answer: str
    score: float = 0.0
    is_follow_up: bool = False


class BoundedClaimItem(BaseModel):
    """Compact representation of a tracked technical claim or contradiction."""

    turn_index: int
    concept_id: str
    statement: str
    verdict: str
    contradiction_detail: str | None = None


class QuestionGenerationContext(BaseModel):
    """Selective, token-bounded generation context built from Phase 7B/7C state."""

    # A. Repository Knowledge
    repo_id: str
    project_name: str
    purpose: str = ""
    problem_statement: str = ""
    system_architecture: str = ""
    relevant_modules: list[str] = Field(default_factory=list)
    relevant_data_flows: list[str] = Field(default_factory=list)
    relevant_decisions: list[str] = Field(default_factory=list)
    verified_facts: list[str] = Field(default_factory=list)
    reasonable_inferences: list[str] = Field(default_factory=list)
    known_limitations: list[str] = Field(default_factory=list)
    unknown_areas: list[str] = Field(default_factory=list)
    known_file_paths: list[str] = Field(default_factory=list)

    # B. Current Investigation Plan
    stage: InterviewStage = InterviewStage.PROJECT_UNDERSTANDING
    stage_title: str = ""
    concept_id: str
    concept_name: str
    concept_description: str = ""
    objective: str
    angle: InvestigationAngle = InvestigationAngle.PURPOSE_AND_VALUE
    angle_label: str = ""
    target_modules: list[str] = Field(default_factory=list)
    evidence_references: list[str] = Field(default_factory=list)
    expected_understanding: list[str] = Field(default_factory=list)
    revisit_reason: str | None = None
    is_follow_up: bool = False
    dependencies: list[str] = Field(default_factory=list)
    version_drift_detected: bool = False

    # C. Conversation Memory
    recent_turns: list[BoundedTurnSummary] = Field(default_factory=list)
    previous_questions: list[str] = Field(default_factory=list)
    previous_objectives: list[str] = Field(default_factory=list)
    concept_status: ConceptStatus = ConceptStatus.NOT_EXPLORED
    understanding_status: UnderstandingStatus = UnderstandingStatus.UNTESTED
    conceptual_understanding: bool = False
    repo_grounded: bool = False
    relevant_claims: list[BoundedClaimItem] = Field(default_factory=list)
    unsupported_claims: list[BoundedClaimItem] = Field(default_factory=list)
    contradictions: list[BoundedClaimItem] = Field(default_factory=list)
    unresolved_explanations: list[str] = Field(default_factory=list)
    open_follow_ups: list[str] = Field(default_factory=list)
    angles_already_explored: list[str] = Field(default_factory=list)

    # D. Repository Evidence
    evidence_items: list[BoundedEvidenceItem] = Field(default_factory=list)

    # E. Interview Configuration
    interview_type: str = "system_design"
    difficulty: str = "medium"
    current_turn: int = 0
    max_turns: int = 5
    remaining_turns: int = 5
    follow_up_count: int = 0
    max_follow_ups: int = 2


class GeneratedQuestionPayload(BaseModel):
    """Structured JSON schema requested from Gemini for a single interview question."""

    question_text: str = Field(
        ...,
        min_length=10,
        max_length=1200,
        description="Natural, concise, single-focus technical interview question.",
    )
    concept_id: str = Field(
        ...,
        min_length=1,
        description="Target concept_id from the supplied investigation plan.",
    )
    investigation_angle: str = Field(
        ...,
        min_length=1,
        description="Compatible InvestigationAngle identifier for this question.",
    )
    question_intent: str = Field(
        ...,
        min_length=5,
        max_length=300,
        description="Concise 1-sentence statement of the technical intent of the question.",
    )
    evidence_ids_used: list[str] = Field(
        default_factory=list,
        description="Subset of supplied evidence_id strings referenced in the question.",
    )
    referenced_turn_ids: list[int] = Field(
        default_factory=list,
        description="Subset of supplied turn_index integers referenced for continuity.",
    )
    follow_up_type: FollowUpType = Field(
        default="none",
        description="Classification of follow-up intent, or 'none' for primary questions.",
    )


class QuestionValidationResult(BaseModel):
    """Outcome of deterministic validation on a structured LLM question output."""

    is_valid: bool
    reasons: list[str] = Field(default_factory=list)


class GenerationMetrics(BaseModel):
    """Safe operational telemetry for question generation (never logs secrets or raw code)."""

    latency_ms: float = 0.0
    provider: str = "unknown"
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    retry_count: int = 0
    validation_failures: list[str] = Field(default_factory=list)
    fallback_used: bool = False
    fallback_reason: str | None = None
