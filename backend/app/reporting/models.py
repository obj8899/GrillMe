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

    @model_validator(mode="after")
    def populate_ten_scale_score(self) -> "DimensionSummary":
        """Ensure ten_scale_score is populated from average_score if default 0.0."""
        if self.ten_scale_score == 0.0 and self.average_score > 0.0:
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
