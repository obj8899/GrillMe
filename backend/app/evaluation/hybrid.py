"""Bounded semantic evaluation and shadow comparison contracts for Phase 8D.2.

Defines typed interfaces separating deterministic verification from Gemini
semantic judgment while keeping application ownership of rubric weights,
official scores, progression, memory, follow-up budgets, and evidence IDs.

In Phase 8D.2 only EvaluationMode.DETERMINISTIC (default) and
EvaluationMode.SHADOW are active. Production hybrid scoring activation is
explicitly deferred to Phase 8D.3.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from backend.app.evaluation.evaluator import BaseEvaluator, FactCheckingEvaluator
from backend.app.evaluation.models import (
    ClaimCategory,
    ClaimVerdict,
    EnhancedEvaluationResult,
    EvaluationConfidence,
    EvaluationMode,
    EvidenceBasis,
    ExtractedClaim,
    SemanticReviewReason,
)
from backend.app.interview.engine.models import (
    ContextChunkRef,
    EvaluationRubric,
    GeneratedQuestion,
)


class FollowUpAction(StrEnum):
    """Controlled semantic follow-up recommendations (advisory in shadow mode)."""

    NONE = "none"
    CLARIFY_AMBIGUITY = "clarify_ambiguity"
    RECONCILE_CONTRADICTION = "reconcile_contradiction"
    REQUEST_EVIDENCE = "request_evidence"
    PROBE_MISSING_DETAIL = "probe_missing_detail"
    REDIRECT_OFF_TOPIC = "redirect_off_topic"
    ADVANCE_DEPTH = "advance_depth"


def validate_unit_interval_score(value: Any) -> float:
    """Validate strictly finite [0.0, 1.0] float without clamping, scaling, or coercing bool."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Expected numeric score in [0.0, 1.0], got {type(value).__name__}.")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError("Score must be finite (NaN/Inf rejected).")
    if num < 0.0 or num > 1.0:
        raise ValueError(f"Score {num} out of normalized inclusive range [0.0, 1.0].")
    return num


class SemanticVerdict(StrEnum):
    """Controlled claim-level semantic verdicts mapped cleanly to EvidenceBasis."""

    SUPPORTED_IMPLEMENTATION = "supported_implementation"
    SUPPORTED_DOCUMENTATION = "supported_documentation"
    REASONABLE_TECHNICAL_EXPLANATION = "reasonable_technical_explanation"
    CANDIDATE_REPORTED_MOTIVATION = "candidate_reported_motivation"
    PARTIALLY_SUPPORTED = "partially_supported"
    UNSUPPORTED = "unsupported"
    CONTRADICTED = "contradicted"
    HYPOTHETICAL_PROPOSAL = "hypothetical_proposal"
    UNCERTAIN_STATEMENT = "uncertain_statement"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


def map_semantic_verdict_to_claim_outcome(
    verdict: SemanticVerdict | ClaimVerdict | str,
) -> tuple[ClaimVerdict, EvidenceBasis]:
    """Map a semantic judge verdict onto official ClaimVerdict and EvidenceBasis enums."""
    v = str(verdict)
    mapping: dict[str, tuple[ClaimVerdict, EvidenceBasis]] = {
        SemanticVerdict.SUPPORTED_IMPLEMENTATION.value: (
            ClaimVerdict.SUPPORTED,
            EvidenceBasis.VERIFIED_IMPLEMENTATION,
        ),
        SemanticVerdict.SUPPORTED_DOCUMENTATION.value: (
            ClaimVerdict.SUPPORTED,
            EvidenceBasis.DOCUMENTED,
        ),
        SemanticVerdict.REASONABLE_TECHNICAL_EXPLANATION.value: (
            ClaimVerdict.GENERAL_KNOWLEDGE,
            EvidenceBasis.REASONABLE_INFERENCE,
        ),
        SemanticVerdict.CANDIDATE_REPORTED_MOTIVATION.value: (
            ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE,
            EvidenceBasis.CANDIDATE_REPORTED,
        ),
        SemanticVerdict.PARTIALLY_SUPPORTED.value: (
            ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE,
            EvidenceBasis.REASONABLE_INFERENCE,
        ),
        SemanticVerdict.UNSUPPORTED.value: (
            ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE,
            EvidenceBasis.UNSUPPORTED,
        ),
        SemanticVerdict.CONTRADICTED.value: (
            ClaimVerdict.CONTRADICTED,
            EvidenceBasis.CONTRADICTED,
        ),
        SemanticVerdict.HYPOTHETICAL_PROPOSAL.value: (
            ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE,
            EvidenceBasis.REASONABLE_INFERENCE,
        ),
        SemanticVerdict.UNCERTAIN_STATEMENT.value: (
            ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE,
            EvidenceBasis.INSUFFICIENT_EVIDENCE,
        ),
        SemanticVerdict.INSUFFICIENT_EVIDENCE.value: (
            ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE,
            EvidenceBasis.INSUFFICIENT_EVIDENCE,
        ),
        ClaimVerdict.SUPPORTED.value: (
            ClaimVerdict.SUPPORTED,
            EvidenceBasis.VERIFIED_IMPLEMENTATION,
        ),
        ClaimVerdict.GENERAL_KNOWLEDGE.value: (
            ClaimVerdict.GENERAL_KNOWLEDGE,
            EvidenceBasis.REASONABLE_INFERENCE,
        ),
    }
    return mapping.get(
        v,
        (ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE, EvidenceBasis.INSUFFICIENT_EVIDENCE),
    )


class SemanticClaimAssessment(BaseModel):
    """Structured claim-level semantic judgment bound to authoritative claim/evidence IDs."""

    claim_id: str | None = Field(default=None, max_length=32)
    parent_claim_id: str | None = Field(default=None, max_length=32)
    sub_claim_id: str | None = Field(default=None, max_length=32)
    statement: str = Field(..., min_length=1, max_length=320)
    category: ClaimCategory = Field(default=ClaimCategory.IMPLEMENTATION)
    verdict: SemanticVerdict | ClaimVerdict = Field(
        default=SemanticVerdict.INSUFFICIENT_EVIDENCE
    )
    evidence_basis: EvidenceBasis | None = Field(default=None)
    role_scope: str | None = Field(default=None, max_length=48)
    evidence_ids: list[str] = Field(default_factory=list, max_length=6)
    justification: str = Field(default="", max_length=320)
    explanation: str = Field(default="", max_length=320)
    ambiguity: str | None = Field(default=None, max_length=180)

    @model_validator(mode="after")
    def sync_fields(self) -> SemanticClaimAssessment:
        if not self.justification and self.explanation:
            self.justification = self.explanation
        elif not self.explanation and self.justification:
            self.explanation = self.justification
        if not self.justification and not self.explanation:
            raise ValueError(
                "SemanticClaimAssessment requires non-empty justification/explanation."
            )
        if not self.parent_claim_id and self.claim_id:
            self.parent_claim_id = self.claim_id
        if self.evidence_basis is None:
            _, basis = map_semantic_verdict_to_claim_outcome(self.verdict)
            self.evidence_basis = basis
        return self


class SemanticEvaluationRequest(BaseModel):
    """Bounded structured input contract for semantic evaluation (anchored fields stripped)."""

    question: str = Field(..., min_length=1, max_length=800)
    candidate_answer: str = Field(..., min_length=1, max_length=3000)
    question_intent: str = Field(default="", max_length=400)
    investigation_objective: str = Field(default="", max_length=400)
    stage: str | None = Field(default=None, max_length=64)
    investigation_angle: str | None = Field(default=None, max_length=64)
    applicable_rubric_criteria: list[str] = Field(default_factory=list, max_length=5)
    expected_understanding: list[str] = Field(default_factory=list, max_length=5)
    extracted_claims: list[dict[str, Any]] = Field(default_factory=list, max_length=10)
    selected_evidence: list[dict[str, Any]] = Field(default_factory=list, max_length=6)
    evidence_ids: list[str] = Field(default_factory=list, max_length=6)
    relevant_history: list[dict[str, Any]] = Field(default_factory=list, max_length=4)
    deterministic_findings: dict[str, Any] = Field(default_factory=dict)
    repository_version: dict[str, Any] = Field(default_factory=dict)


class SemanticEvaluationResult(BaseModel):
    """Validated semantic judge output (application resolves authoritative citations)."""

    answer_relevance: float = Field(..., ge=0.0, le=1.0)
    conceptual_assessment: str = Field(default="", max_length=300)
    conceptual_correctness: float = Field(default=0.0, ge=0.0, le=1.0)
    technical_correctness: float = Field(default=0.0, ge=0.0, le=1.0)
    reasoning_quality: float = Field(default=0.0, ge=0.0, le=1.0)
    technical_reasoning_quality: float = Field(default=0.0, ge=0.0, le=1.0)
    completeness: float = Field(default=0.0, ge=0.0, le=1.0)
    claim_assessments: list[SemanticClaimAssessment] = Field(default_factory=list, max_length=12)
    evidence_references: list[str] = Field(default_factory=list, max_length=12)
    resolved_citations: list[dict[str, Any]] = Field(default_factory=list, max_length=12)
    missing_key_points: list[str] = Field(default_factory=list, max_length=6)
    missing_reasoning: list[str] = Field(default_factory=list, max_length=6)
    contradictions: list[str] = Field(default_factory=list, max_length=6)
    clarification_required: bool = Field(default=False)
    clarification_objective: str | None = Field(default=None, max_length=240)
    clarification_reason: str | None = Field(default=None, max_length=240)
    recommended_follow_up_action: FollowUpAction = Field(default=FollowUpAction.NONE)
    follow_up_recommended: bool = Field(default=False)
    feedback: str = Field(default="", max_length=500)
    candidate_facing_feedback: str = Field(default="", max_length=500)
    uncertainty_reasons: list[SemanticReviewReason] = Field(default_factory=list, max_length=6)
    confidence_status: EvaluationConfidence = Field(
        default=EvaluationConfidence.PARTIAL_CONFIDENCE
    )

    @field_validator(
        "answer_relevance",
        "conceptual_correctness",
        "technical_correctness",
        "reasoning_quality",
        "technical_reasoning_quality",
        "completeness",
        mode="before",
    )
    @classmethod
    def check_scores(cls, value: Any) -> float:
        return validate_unit_interval_score(value)

    @model_validator(mode="after")
    def sync_aliases(self) -> SemanticEvaluationResult:
        if not self.feedback and self.candidate_facing_feedback:
            self.feedback = self.candidate_facing_feedback
        elif not self.candidate_facing_feedback and self.feedback:
            self.candidate_facing_feedback = self.feedback
        if not self.feedback and not self.candidate_facing_feedback:
            raise ValueError("SemanticEvaluationResult requires non-empty feedback.")

        if self.technical_correctness == 0.0 and self.conceptual_correctness > 0.0:
            self.technical_correctness = self.conceptual_correctness
        elif self.conceptual_correctness == 0.0 and self.technical_correctness > 0.0:
            self.conceptual_correctness = self.technical_correctness

        if self.reasoning_quality == 0.0 and self.technical_reasoning_quality > 0.0:
            self.reasoning_quality = self.technical_reasoning_quality
        elif self.technical_reasoning_quality == 0.0 and self.reasoning_quality > 0.0:
            self.technical_reasoning_quality = self.reasoning_quality

        if not self.missing_key_points and self.missing_reasoning:
            self.missing_key_points = list(self.missing_reasoning)
        elif not self.missing_reasoning and self.missing_key_points:
            self.missing_reasoning = list(self.missing_key_points)

        if not self.clarification_objective and self.clarification_reason:
            self.clarification_objective = self.clarification_reason
        elif not self.clarification_reason and self.clarification_objective:
            self.clarification_reason = self.clarification_objective

        return self


class SemanticJudgeMetrics(BaseModel):
    """Operational telemetry tracking latency, tokens, status, retries, and HTTP attempts."""

    provider: str = "none"
    model: str = ""
    latency_ms: float = 0.0
    token_usage_available: bool = False
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    thinking_tokens: int | None = None
    cached_tokens: int | None = None
    total_tokens: int | None = None
    http_status: int | None = None
    finish_reason: str | None = None
    failure_category: str | None = None
    schema_version: str | None = None
    truncation_detected: bool = False
    validation_errors: list[dict[str, str]] = Field(default_factory=list, max_length=8)
    logical_requests: int = 0
    http_attempts: int = 0
    retry_count: int = 0


class ShadowComparisonRecord(BaseModel):
    """Bounded internal diagnostic comparing deterministic and shadow semantic outputs.

    Stored inside SQLite LangGraph checkpoints only; excluded from InterviewResponse
    and ComprehensiveReport public payloads.
    """

    interview_id: str | None = None
    turn_index: int = 0
    is_follow_up: bool = False
    repository_version: dict[str, Any] = Field(default_factory=dict)
    routing_decision: str = "disabled"  # 'disabled' | 'skipped' | 'executed'
    routing_reason: str = ""
    semantic_review_reasons: list[str] = Field(default_factory=list)
    deterministic_overall_score: float = 0.0
    deterministic_correctness: bool = False
    deterministic_grounded: bool = False
    deterministic_should_follow_up: bool = False
    deterministic_confidence_status: str = EvaluationConfidence.HIGH_CONFIDENCE.value
    semantic_answer_relevance: float | None = None
    semantic_technical_correctness: float | None = None
    semantic_completeness: float | None = None
    semantic_clarification_required: bool | None = None
    semantic_follow_up_recommended: bool | None = None
    semantic_follow_up_action: str | None = None
    semantic_confidence_status: str | None = None
    claim_disagreements: list[str] = Field(default_factory=list, max_length=12)
    evidence_disagreement: bool = False
    follow_up_disagreement: bool = False
    validation_status: str = "skipped"  # 'valid' | 'rejected' | 'error' | 'skipped'
    provider: str = "none"
    model: str = ""
    latency_ms: float = 0.0
    token_usage_available: bool = False
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    thinking_tokens: int | None = None
    cached_tokens: int | None = None
    total_tokens: int | None = None
    http_status: int | None = None
    finish_reason: str | None = None
    failure_category: str | None = None
    schema_version: str | None = None
    truncation_detected: bool = False
    validation_errors: list[dict[str, str]] = Field(default_factory=list, max_length=8)
    logical_requests: int = 0
    http_attempts: int = 0
    retry_count: int = 0
    failure_reason: str | None = None
    recorded_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class EvaluationStrategy(ABC):
    """Strategy interface uniting deterministic and shadow modes (hybrid deferred to 8D.3)."""

    @property
    @abstractmethod
    def mode(self) -> EvaluationMode:
        """Operational mode implemented by this strategy."""

    @abstractmethod
    def evaluate(
        self,
        question: str | GeneratedQuestion,
        candidate_answer: str,
        context_chunks: Sequence[ContextChunkRef | dict[str, Any]] | None,
        rubric: EvaluationRubric | dict[str, Any] | None = None,
    ) -> EnhancedEvaluationResult:
        """Run evaluation under this strategy while preserving official schema contracts."""


class DeterministicEvaluationStrategy(EvaluationStrategy):
    """Operational default deterministic strategy backed by FactCheckingEvaluator."""

    def __init__(self, evaluator: BaseEvaluator | None = None) -> None:
        self.evaluator = evaluator or FactCheckingEvaluator()

    @property
    def mode(self) -> EvaluationMode:
        return EvaluationMode.DETERMINISTIC

    def evaluate(
        self,
        question: str | GeneratedQuestion,
        candidate_answer: str,
        context_chunks: Sequence[ContextChunkRef | dict[str, Any]] | None,
        rubric: EvaluationRubric | dict[str, Any] | None = None,
    ) -> EnhancedEvaluationResult:
        result = self.evaluator.evaluate(
            question=question,
            candidate_answer=candidate_answer,
            context_chunks=context_chunks,
            rubric=rubric,
        )
        result.evaluation_mode = EvaluationMode.DETERMINISTIC
        return result


def build_semantic_evaluation_request(
    *,
    question: str,
    candidate_answer: str,
    context_chunks: Sequence[ContextChunkRef | dict[str, Any]] | None,
    deterministic_result: EnhancedEvaluationResult,
    rubric: EvaluationRubric | dict[str, Any] | None = None,
    extracted_claims: Sequence[ExtractedClaim] | None = None,
    question_intent: str = "",
    investigation_objective: str = "",
    relevant_history: list[dict[str, Any]] | None = None,
    repository_version: dict[str, Any] | None = None,
    include_deterministic_findings: bool = False,
) -> SemanticEvaluationRequest:
    """Assemble a bounded, unanchored SemanticEvaluationRequest from existing turn artifacts.

    By default, deterministic scores, tiers, and correctness verdicts are omitted so
    Gemini evaluates the evidence independently without numerical anchoring.
    """
    criteria: list[str] = []
    expected_understanding: list[str] = []
    stage: str | None = None
    angle: str | None = None
    if isinstance(rubric, EvaluationRubric):
        criteria = [c[:220] for c in rubric.criteria[:5]]
        expected_understanding = [str(k)[:200] for k in rubric.expected_concepts[:5]]
        stage = rubric.stage
        angle = rubric.investigation_angle
        if not question_intent and rubric.question_intent:
            question_intent = rubric.question_intent
    elif isinstance(rubric, dict):
        criteria = [str(c)[:220] for c in (rubric.get("criteria") or [])[:5]]
        expected_understanding = [str(k)[:200] for k in (rubric.get("expected_concepts") or [])[:5]]
        stage = str(rubric["stage"]) if rubric.get("stage") else None
        angle = str(rubric["investigation_angle"]) if rubric.get("investigation_angle") else None
        if not question_intent and rubric.get("question_intent"):
            question_intent = str(rubric["question_intent"])

    selected_ev: list[dict[str, Any]] = []
    ev_ids: list[str] = []
    for idx, raw in enumerate(list(context_chunks or [])[:6], start=1):
        eid = f"ev_{idx}"
        ev_ids.append(eid)
        if isinstance(raw, ContextChunkRef):
            fp = raw.file_path
            fp_low = fp.lower()
            src_type = (
                "documentation"
                if fp_low.endswith((".md", ".txt", ".rst")) or "readme" in fp_low
                else "executable_code"
            )
            selected_ev.append(
                {
                    "evidence_id": eid,
                    "file_path": fp,
                    "source_type": src_type,
                    "symbol_name": raw.symbol_name,
                    "start_line": raw.start_line,
                    "end_line": raw.end_line,
                    "snippet": (raw.content or "")[:700],
                }
            )
        elif isinstance(raw, dict):
            fp = str(raw.get("file_path") or "unknown")
            fp_low = fp.lower()
            src_type = (
                "documentation"
                if fp_low.endswith((".md", ".txt", ".rst")) or "readme" in fp_low
                else "executable_code"
            )
            selected_ev.append(
                {
                    "evidence_id": eid,
                    "file_path": fp,
                    "source_type": src_type,
                    "symbol_name": raw.get("symbol_name"),
                    "start_line": raw.get("start_line"),
                    "end_line": raw.get("end_line"),
                    "snippet": str(raw.get("content") or "")[:700],
                }
            )

    source_claims = (
        list(extracted_claims)
        if extracted_claims is not None
        else list(deterministic_result.claims)
    )
    bounded_claims = [
        {
            "claim_id": cl.claim_id,
            "statement": cl.statement[:280],
            "category": cl.category.value,
            "polarity": cl.polarity,
        }
        for cl in source_claims[:10]
    ]

    bounded_history: list[dict[str, Any]] = []
    for h in list(relevant_history or [])[-4:]:
        if isinstance(h, dict):
            bounded_history.append(
                {
                    "turn_index": h.get("turn_index"),
                    "topic": str(h.get("topic") or "")[:80],
                    "question": str(h.get("question") or "")[:200],
                    "candidate_answer": str(h.get("candidate_answer") or "")[:280],
                }
            )

    det_summary: dict[str, Any] = {}
    if include_deterministic_findings:
        det_summary = {
            "confidence_status": deterministic_result.confidence_status.value,
            "semantic_review_reasons": [
                r.value for r in deterministic_result.semantic_review_reasons
            ],
            "verifications": [
                {
                    "claim_id": v.claim_id,
                    "verdict": v.verdict.value,
                    "evidence_basis": v.evidence_basis.value if v.evidence_basis else None,
                }
                for v in deterministic_result.verifications[:8]
            ],
        }

    return SemanticEvaluationRequest(
        question=(question or "")[:800],
        candidate_answer=(candidate_answer or "")[:3000],
        question_intent=question_intent[:400],
        investigation_objective=investigation_objective[:400],
        stage=stage,
        investigation_angle=angle,
        applicable_rubric_criteria=criteria,
        expected_understanding=expected_understanding,
        extracted_claims=bounded_claims,
        selected_evidence=selected_ev,
        evidence_ids=ev_ids,
        relevant_history=bounded_history,
        deterministic_findings=det_summary,
        repository_version=dict(repository_version or {}),
    )
