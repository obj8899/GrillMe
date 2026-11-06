"""GrillMe evaluation package: LLM-based answer evaluation and evidence-based fact-checking."""

from backend.app.evaluation.evaluator import (
    BaseEvaluator,
    FactCheckingEvaluator,
    MockEvaluator,
    extract_deterministic_claims,
    normalize_context_chunks,
)
from backend.app.evaluation.models import (
    ClaimCategory,
    ClaimVerdict,
    ClaimVerification,
    DimensionScore,
    DiscrepancyReport,
    DiscrepancySeverity,
    EnhancedEvaluationResult,
    EvaluationDimensions,
    EvidenceCitation,
    ExtractedClaim,
)
from backend.app.evaluation.pipeline import (
    EvaluationPipeline,
    build_retrieval_query,
)
from backend.app.evaluation.prompts import (
    CANDIDATE_ANSWER_END,
    CANDIDATE_ANSWER_START,
    CLAIM_EXTRACTION_SYSTEM_PROMPT,
    CLAIM_VERIFICATION_SYSTEM_PROMPT,
    EVALUATION_SYSTEM_PROMPT,
    EVIDENCE_GROUNDING_DIRECTIVE,
    INTERVIEW_QUESTION_END,
    INTERVIEW_QUESTION_START,
    PROMPT_INJECTION_DIRECTIVE,
    REPOSITORY_EVIDENCE_END,
    REPOSITORY_EVIDENCE_START,
    RUBRIC_END,
    RUBRIC_START,
    build_claim_extraction_prompt,
    build_claim_verification_prompt,
    build_evaluation_prompt,
    format_candidate_answer,
    format_interview_question,
    format_repository_evidence,
    format_rubric,
)

__all__ = [
    # Pipeline
    "EvaluationPipeline",
    "build_retrieval_query",
    # Evaluator abstractions & engines
    "BaseEvaluator",
    "FactCheckingEvaluator",
    "MockEvaluator",
    "extract_deterministic_claims",
    "normalize_context_chunks",
    # Models and Enums
    "ClaimCategory",
    "ClaimVerdict",
    "DiscrepancySeverity",
    "ExtractedClaim",
    "EvidenceCitation",
    "ClaimVerification",
    "DiscrepancyReport",
    "DimensionScore",
    "EvaluationDimensions",
    "EnhancedEvaluationResult",
    # Delimiters and Directives
    "CANDIDATE_ANSWER_START",
    "CANDIDATE_ANSWER_END",
    "REPOSITORY_EVIDENCE_START",
    "REPOSITORY_EVIDENCE_END",
    "INTERVIEW_QUESTION_START",
    "INTERVIEW_QUESTION_END",
    "RUBRIC_START",
    "RUBRIC_END",
    "PROMPT_INJECTION_DIRECTIVE",
    "EVIDENCE_GROUNDING_DIRECTIVE",
    # System Prompts & Builders
    "CLAIM_EXTRACTION_SYSTEM_PROMPT",
    "CLAIM_VERIFICATION_SYSTEM_PROMPT",
    "EVALUATION_SYSTEM_PROMPT",
    "format_candidate_answer",
    "format_interview_question",
    "format_repository_evidence",
    "format_rubric",
    "build_claim_extraction_prompt",
    "build_claim_verification_prompt",
    "build_evaluation_prompt",
]
