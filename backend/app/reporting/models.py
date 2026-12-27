"""Pydantic schemas and domain models for Phase 5 interview report synthesis."""

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from backend.app.evaluation.models import (
    ClaimVerdict,
    DiscrepancySeverity,
    EvidenceCitation,
)
from backend.app.interview.engine.models import FinalReportResult


class PerformanceBand(StrEnum):
    """Overall candidate performance categorization band."""

    EXCEPTIONAL = "exceptional"  # 8.5 - 10.0
    PROFICIENT = "proficient"  # 7.0 - 8.4
    DEVELOPING = "developing"  # 5.0 - 6.9
    NEEDS_WORK = "needs_work"  # 0.0 - 4.9

    @classmethod
    def from_score(cls, score: float) -> "PerformanceBand":
        """Map a 0.0-10.0 score to the corresponding performance band."""
        if score >= 8.5:
            return cls.EXCEPTIONAL
        if score >= 7.0:
            return cls.PROFICIENT
        if score >= 5.0:
            return cls.DEVELOPING
        return cls.NEEDS_WORK


class DimensionSummary(BaseModel):
    """Aggregate evaluation for a specific rubric dimension across all turns."""

    dimension_name: str = Field(
        ..., min_length=1, description="Dimension name, e.g. 'technical_accuracy'"
    )
    average_score: float = Field(
        ..., ge=1.0, le=5.0, description="Mean dimension score on 1.0-5.0 scale"
    )
    ten_scale_score: float = Field(
        default=0.0, ge=0.0, le=10.0, description="Normalized score on 0.0-10.0 scale"
    )
    top_strengths: list[str] = Field(
        default_factory=list, description="Consolidated observed strengths in this dimension"
    )
    common_gaps: list[str] = Field(
        default_factory=list, description="Consolidated observed gaps or shortcomings"
    )
    rationale_summary: str | None = Field(
        default=None, description="Qualitative summary of performance in this dimension"
    )
    applicable: bool = Field(
        default=True,
        description="False when no evaluated turns in this interview assessed this dimension",
    )
    assessed_turns: int = Field(
        default=0,
        ge=0,
        description="Number of turns where this dimension was applicable and scored",
    )

    @model_validator(mode="after")
    def populate_ten_scale_score(self) -> "DimensionSummary":
        """Ensure ten_scale_score is populated from average_score when applicable."""
        if self.applicable and self.ten_scale_score == 0.0 and self.average_score > 0.0:
            self.ten_scale_score = round(self.average_score * 2.0, 1)
        return self


class TopicPerformance(BaseModel):
    """Performance evaluation for an architectural topic or component across turns."""

    topic_name: str = Field(..., min_length=1, description="Topic name, e.g. 'Persistence Layer'")
    turns_count: int = Field(default=1, ge=1, description="Number of turns evaluating this topic")
    average_score: float = Field(
        ..., ge=0.0, le=10.0, description="Average score across turns on this topic"
    )
    status: Literal["proficient", "needs_improvement"] = Field(
        ..., description="'proficient' if average_score >= 7.0 else 'needs_improvement'"
    )
    strengths: list[str] = Field(
        default_factory=list, description="Demonstrated proficiencies on this topic"
    )
    weaknesses: list[str] = Field(
        default_factory=list, description="Identified knowledge gaps or inaccuracies on this topic"
    )
    questions_asked: list[str] = Field(
        default_factory=list, description="Questions presented to candidate on this topic"
    )


class EvidenceHighlight(BaseModel):
    """Specific code citation linked to a candidate assertion in the report."""

    claim_quote: str = Field(..., min_length=1, description="Candidate's statement or quote")
    verdict: ClaimVerdict = Field(..., description="Fact-checking verdict")
    file_path: str = Field(..., min_length=1, description="Repository file path")
    start_line: int | None = Field(default=None, ge=1, description="1-based start line")
    end_line: int | None = Field(default=None, ge=1, description="1-based end line")
    symbol_name: str | None = Field(
        default=None, description="Referenced class, function, or symbol"
    )
    snippet: str | None = Field(default=None, description="Relevant source code excerpt")
    explanation: str = Field(..., min_length=1, description="Technical grounding commentary")


class DiscrepancyExplanation(BaseModel):
    """Educational deep-dive into a contradicted assertion and the actual codebase behavior."""

    topic: str = Field(..., min_length=1, description="Architectural module or subject")
    candidate_assertion: str = Field(..., min_length=1, description="What the candidate claimed")
    codebase_reality: str = Field(..., min_length=1, description="How the codebase actually works")
    citation: EvidenceCitation = Field(..., description="Citation to contradicting code")
    severity: DiscrepancySeverity = Field(
        default=DiscrepancySeverity.MODERATE, description="Severity of the contradiction"
    )
    conceptual_explanation: str = Field(
        ..., min_length=1, description="Educational explanation of why this distinction matters"
    )
    remediation_advice: str = Field(
        ..., min_length=1, description="Concrete recommendation for studying the implementation"
    )
    turn_number: int = Field(default=1, ge=1, description="1-based turn number where reported")
    is_resolved: bool = Field(
        default=False, description="Whether resolved cleanly by candidate in a later follow-up"
    )
    resolution_note: str | None = Field(
        default=None, description="Explanation of how discrepancy was resolved or clarified"
    )


class SuggestedAnswerOutline(BaseModel):
    """Question-scoped, evidence-grounded answer improvement structure."""

    core_point: str = Field(default="", description="Direct core thesis answering the question")
    supporting_repository_evidence: list[str] = Field(
        default_factory=list, description="Verified repository files/symbols supporting the point"
    )
    technical_explanation: str = Field(
        default="", description="Grounded mechanism or architectural explanation"
    )
    relevant_engineering_tradeoff: str | None = Field(
        default=None, description="Applicable engineering tradeoff when relevant to question"
    )
    important_limitation: str | None = Field(
        default=None, description="Relevant scope constraint or limitation when applicable"
    )
    illustrative_example_answer: str | None = Field(
        default=None,
        description="Concise illustrative example answer, populated only when evidence suffices",
    )
    evidence_sufficient_for_example: bool = Field(
        default=False,
        description="Whether verified evidence is sufficient for an illustrative example answer",
    )
    outline_note: str | None = Field(
        default=None, description="Scope or evidence sufficiency note for candidate revision"
    )


class ExecutiveAssessment(BaseModel):
    """Structured executive coaching overview of the completed interview."""

    repository_identity: str = Field(
        default="", description="Repository identifier and project name"
    )
    project_purpose: str | None = Field(default=None, description="Verified project purpose")
    interview_type: str = Field(default="general", description="Selected interview track")
    difficulty: str = Field(default="medium", description="Selected interview difficulty")
    primary_questions_count: int = Field(default=0, ge=0, description="Primary questions asked")
    follow_up_questions_count: int = Field(default=0, ge=0, description="Adaptive follow-ups asked")
    total_evaluated_answers: int = Field(default=0, ge=0, description="Total evaluated responses")
    overall_official_score: float = Field(
        default=0.0, ge=0.0, le=10.0, description="Frozen deterministic official score"
    )
    demonstrated_strengths: list[str] = Field(
        default_factory=list, description="Key strengths observed in answered concepts"
    )
    top_improvement_opportunity: str = Field(
        default="", description="Highest-impact technical improvement priority"
    )
    coverage_limitations: list[str] = Field(
        default_factory=list,
        description="Honest scope limits distinguishing untested concepts from weaknesses",
    )
    recommended_next_priority: str = Field(
        default="", description="Immediate concrete next revision focus"
    )
    is_limited_scope: bool = Field(
        default=False, description="True when brief interview leaves major blueprint areas untested"
    )


class ConceptFinding(BaseModel):
    """Personalized strength or gap finding tied to repository concepts and modules."""

    concept_name: str = Field(..., min_length=1, description="Human-readable concept title")
    stage: str = Field(default="", description="Candidate-facing interview stage label")
    status: str = Field(default="", description="Finding status (demonstrated, partial, gap)")
    understanding_level: str = Field(
        default="", description="Observed understanding classification"
    )
    summary: str = Field(default="", description="Concise grounded coaching explanation")
    supporting_modules: list[str] = Field(
        default_factory=list, description="Verified repository modules/files"
    )
    evidence_references: list[str] = Field(
        default_factory=list, description="Grounded code citations"
    )
    turn_numbers: list[int] = Field(default_factory=list, description="1-based turn indices")


class ClaimReviewItem(BaseModel):
    """Candidate-facing claim verification record preserving epistemic distinctions."""

    claim_id: str = Field(default="", description="Claim identifier within turn")
    turn_number: int = Field(..., ge=1, description="1-based turn number")
    topic: str = Field(default="", description="Investigation topic")
    statement: str = Field(default="", description="Extracted candidate technical assertion")
    category: str = Field(default="", description="Claim category")
    evidence_basis: str = Field(
        default="insufficient_evidence",
        description="Epistemic verification classification (EvidenceBasis)",
    )
    verdict: str = Field(
        default="unverified_insufficient_evidence", description="Claim verification verdict"
    )
    explanation: str = Field(default="", description="Concise grounding explanation")
    evidence_references: list[str] = Field(default_factory=list, description="Grounded citations")
    is_retracted_or_resolved: bool = Field(
        default=False, description="True when retracted or resolved in later turn"
    )
    resolution_note: str | None = Field(
        default=None, description="Context explaining resolution or retraction"
    )
    historical_evidence_basis: str | None = Field(
        default=None,
        description=(
            "Original upstream EvidenceBasis preserved when report-level assessment differs"
        ),
    )
    report_assessment_note: str | None = Field(
        default=None,
        description=(
            "Explanation when report-level evidence assessment overrides upstream display label"
        ),
    )


class StageCoverageSummary(BaseModel):
    """Coverage summary for a single hybrid interview methodology stage."""

    stage_id: str = Field(default="", description="Internal stage key")
    stage_name: str = Field(default="", description="Candidate-facing stage label")
    total_planned_concepts: int = Field(default=0, ge=0)
    explored_concepts: int = Field(default=0, ge=0)
    understood_concepts: int = Field(default=0, ge=0)
    partial_or_clarification_concepts: int = Field(default=0, ge=0)
    untested_concepts: int = Field(default=0, ge=0)
    coverage_status: str = Field(
        default="untested", description="covered, partially_covered, untested"
    )
    explored_concept_names: list[str] = Field(default_factory=list)
    untested_concept_names: list[str] = Field(default_factory=list)


class InterviewCoverageAnalysis(BaseModel):
    """5-stage blueprint coverage accounting separated from session completion."""

    stages: list[StageCoverageSummary] = Field(default_factory=list)
    total_planned_concepts: int = Field(default=0, ge=0)
    explored_concepts_count: int = Field(default=0, ge=0)
    untested_concepts_count: int = Field(default=0, ge=0)
    untested_concepts: list[str] = Field(default_factory=list)
    session_completion_summary: str = Field(default="")
    coverage_note: str = Field(default="")


class RevisionRoadmapItem(BaseModel):
    """Prioritized post-interview study and practice recommendation."""

    priority: int = Field(..., ge=1, description="1-based priority rank")
    topic_or_concept: str = Field(..., min_length=1, description="Target concept or component")
    why_it_matters: str = Field(default="", description="Impact derived from interview findings")
    target_files_or_modules: list[str] = Field(
        default_factory=list, description="Exact repository files or modules to inspect"
    )
    what_to_review_and_practice: str = Field(default="", description="Concrete study action")
    verification_goal: str = Field(default="", description="Observable skill target")


class RetryPracticeQuestion(BaseModel):
    """Actionable interview question generated for candidate self-practice on weak topics."""

    question_id: str = Field(
        ..., min_length=1, description="Unique question identifier, e.g. 'retry_1'"
    )
    topic: str = Field(..., min_length=1, description="Targeted topic or component")
    target_weakness: str = Field(
        ..., min_length=1, description="Specific gap or contradiction being addressed"
    )
    prompt: str = Field(..., min_length=1, description="Interview question prompt for practice")
    difficulty: str = Field(
        default="medium", description="Question difficulty: junior, medium, senior"
    )
    hint: str = Field(..., min_length=1, description="Guidance or key concepts to consider")
    code_reference_file: str | None = Field(
        default=None, description="Repository file candidate should study"
    )
    target_concept: str = Field(default="", description="Human-readable concept target")
    reason_for_retry: str = Field(default="", description="Coaching rationale for practicing this")
    relevant_turn_number: int = Field(default=1, ge=1, description="Originating turn index")
    expected_learning_objective: str = Field(
        default="", description="Key understanding point to establish"
    )
    is_extension_question: bool = Field(
        default=False, description="True when deeper extension prompt for strong answer"
    )


class TurnScorecard(BaseModel):
    """Summary of an individual interview turn in the final report scorecard."""

    turn_index: int = Field(..., ge=0, description="0-based turn index")
    topic: str = Field(..., min_length=1, description="Topic tested in this turn")
    question: str = Field(..., min_length=1, description="Question asked")
    candidate_answer_excerpt: str = Field(
        ..., description="Excerpt or full text of candidate answer"
    )
    overall_score: float = Field(..., ge=0.0, le=10.0, description="Awarded score on 0-10 scale")
    correctness: bool = Field(default=True, description="Whether answer was fundamentally sound")
    is_follow_up: bool = Field(
        default=False, description="Whether this turn was an adaptive follow-up"
    )
    key_strengths: list[str] = Field(default_factory=list, description="Strengths observed in turn")
    key_gaps: list[str] = Field(default_factory=list, description="Shortcomings observed in turn")
    question_id: str = Field(default="", description="Stable candidate-facing turn label")
    primary_turn_number: int = Field(default=1, ge=1, description="1-based primary question index")
    follow_up_position: int = Field(
        default=0, ge=0, description="0 for primary turn, 1..N for follow-up sequence"
    )
    full_candidate_answer: str = Field(
        default="", description="Complete untruncated candidate response"
    )
    applicable_dimensions: list[str] = Field(
        default_factory=list, description="Rubric dimensions applicable to this question"
    )
    explained_correctly: list[str] = Field(
        default_factory=list, description="Accurate points explained by candidate"
    )
    missing_reasoning: list[str] = Field(
        default_factory=list, description="Expected reasoning missing from response"
    )
    incorrect_statements: list[str] = Field(
        default_factory=list, description="Contradicted or inaccurate technical assertions"
    )
    unsupported_claims: list[str] = Field(
        default_factory=list, description="Unverified assertions lacking repository evidence"
    )
    relevant_evidence: list[str] = Field(
        default_factory=list, description="Formatted grounded code citations"
    )
    recommended_improvement: str = Field(
        default="", description="Actionable question-scoped coaching improvement"
    )
    suggested_answer_outline: SuggestedAnswerOutline | None = Field(
        default=None, description="Evidence-grounded answer improvement structure"
    )
    related_concepts_to_revise: list[str] = Field(
        default_factory=list, description="Related concepts/modules to review"
    )


class ComprehensiveReport(BaseModel):
    """Full performance report synthesizing multi-turn evaluations, evidence, and next steps."""

    # Session Metadata
    interview_id: str = Field(..., min_length=1, description="Unique interview identifier")
    repo_id: str = Field(..., min_length=1, description="Canonical repository identifier")
    candidate_id: str | None = Field(default=None, description="Optional candidate identifier")
    created_at: str = Field(..., description="UTC ISO timestamp of interview start")
    completed_at: str = Field(..., description="UTC ISO timestamp of interview completion")
    total_turns: int = Field(default=0, ge=0, description="Total completed interview turns")

    # Executive Summary & Scoring
    overall_score: float = Field(
        ..., ge=0.0, le=10.0, description="Overall mean score on 0-10 scale"
    )
    performance_band: PerformanceBand = Field(
        default=PerformanceBand.DEVELOPING, description="Categorization performance band"
    )
    executive_summary: str = Field(..., min_length=1, description="Holistic assessment narrative")
    key_strengths: list[str] = Field(
        default_factory=list, description="Top overall technical strengths"
    )
    critical_growth_areas: list[str] = Field(
        default_factory=list, description="Primary technical areas requiring improvement"
    )

    # Detailed Breakdowns
    dimensional_breakdown: list[DimensionSummary] = Field(
        default_factory=list, description="Aggregated 4-dimension rubric performance"
    )
    topic_breakdowns: list[TopicPerformance] = Field(
        default_factory=list, description="Per-topic performance evaluations"
    )
    weak_topics: list[str] = Field(
        default_factory=list, description="Topics requiring practice (< 7.0 score)"
    )
    strong_topics: list[str] = Field(
        default_factory=list, description="Topics demonstrating proficiency (>= 7.0 score)"
    )

    # Ground-Truth Evidence & Remediation
    evidence_highlights: list[EvidenceHighlight] = Field(
        default_factory=list, description="Corroborated claims and code citations"
    )
    discrepancy_explanations: list[DiscrepancyExplanation] = Field(
        default_factory=list, description="Detailed explanations of contradicted code"
    )

    # Actionable Next Steps
    retry_questions: list[RetryPracticeQuestion] = Field(
        default_factory=list, description="Targeted practice questions for weak topics"
    )
    actionable_recommendations: list[str] = Field(
        default_factory=list, description="Concrete self-study advice and coding exercises"
    )

    # Turn-by-turn Scorecard
    turn_scorecards: list[TurnScorecard] = Field(
        default_factory=list, description="Chronological record of turn evaluations"
    )

    # Phase 8E Personalized Coaching Extensions (Additive & Backward-Compatible)
    report_version: str = Field(default="8e.1", description="Report contract version")
    interview_type: str = Field(default="general", description="Configured interview track")
    difficulty: str = Field(default="medium", description="Configured interview difficulty")
    primary_questions_count: int = Field(
        default=0, ge=0, description="Count of primary interview questions asked"
    )
    follow_up_questions_count: int = Field(
        default=0, ge=0, description="Count of adaptive follow-up questions asked"
    )
    repository_version: dict[str, Any] = Field(
        default_factory=dict, description="Indexed repository version metadata"
    )
    executive_assessment: ExecutiveAssessment | None = Field(
        default=None, description="Structured executive interview coaching summary"
    )
    concept_strengths: list[ConceptFinding] = Field(
        default_factory=list, description="Demonstrated concept strengths grounded in evidence"
    )
    concept_gaps: list[ConceptFinding] = Field(
        default_factory=list, description="Observed knowledge gaps or partial explanations"
    )
    claim_reviews: list[ClaimReviewItem] = Field(
        default_factory=list, description="Epistemic verification review of candidate claims"
    )
    coverage_analysis: InterviewCoverageAnalysis | None = Field(
        default=None, description="5-stage blueprint coverage accounting"
    )
    revision_roadmap: list[RevisionRoadmapItem] = Field(
        default_factory=list, description="Prioritized repository revision plan"
    )

    @model_validator(mode="before")
    @classmethod
    def derive_topic_lists_and_band(cls, data: Any) -> Any:
        """Derive weak_topics, strong_topics, and performance_band if omitted."""
        if not isinstance(data, dict):
            return data

        score = float(data.get("overall_score", 0.0))
        if "performance_band" not in data or not data["performance_band"]:
            data["performance_band"] = PerformanceBand.from_score(score)

        topics = data.get("topic_breakdowns", [])
        if topics and isinstance(topics, list):
            weak = list(data.get("weak_topics", []))
            strong = list(data.get("strong_topics", []))
            for top in topics:
                if isinstance(top, TopicPerformance):
                    t_name = top.topic_name
                    t_score = top.average_score
                elif isinstance(top, dict):
                    t_name = top.get("topic_name", "")
                    t_score = float(top.get("average_score", 0.0))
                else:
                    continue

                if t_score < 7.0 and t_name not in weak:
                    weak.append(t_name)
                elif t_score >= 7.0 and t_name not in strong:
                    strong.append(t_name)

            if "weak_topics" not in data or not data["weak_topics"]:
                data["weak_topics"] = weak
            if "strong_topics" not in data or not data["strong_topics"]:
                data["strong_topics"] = strong

        return data

    def to_final_report_result(self) -> FinalReportResult:
        """Convert to legacy Phase 3 FinalReportResult for 100% backward compatibility."""
        return FinalReportResult(
            interview_id=self.interview_id,
            repo_id=self.repo_id,
            total_turns=self.total_turns,
            average_score=self.overall_score,
            weak_topics=self.weak_topics,
            strong_topics=self.strong_topics,
            summary=self.executive_summary,
            recommendations=self.actionable_recommendations,
            completed_at=self.completed_at,
        )
