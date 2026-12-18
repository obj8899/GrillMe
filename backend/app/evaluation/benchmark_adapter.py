"""Reproducible benchmark fingerprinting and frozen semantic comparison adapter (Phase 8D.3B).

Provides:
1. Material-input SHA-256 fingerprinting covering all 9 reproducibility inputs
   (case_id, answer, question, rubric, evidence context, prompt version, model,
   generation config, schema version) for safe cached live resume.
2. Frozen benchmark-only qualitative tier & verdict derivation from multidimensional
   SemanticEvaluationResult outputs, enabling transparent deterministic vs semantic
   comparisons without activating hybrid production scoring.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, Field

from backend.app.evaluation.hybrid import SemanticEvaluationResult, SemanticVerdict
from backend.app.evaluation.models import EvaluationConfidence

SEMANTIC_PROMPT_VERSION = "8d3b.v1"
SEMANTIC_SCHEMA_VERSION = "8d3b.schema.v1"


def compute_case_input_fingerprint(
    *,
    case_id: str,
    candidate_answer: str,
    question: str,
    rubric: Mapping[str, Any] | Any,
    evidence_context: Sequence[Mapping[str, Any]] | Any,
    prompt_version: str = SEMANTIC_PROMPT_VERSION,
    model_id: str = "",
    generation_config: Mapping[str, Any] | None = None,
    schema_version: str = SEMANTIC_SCHEMA_VERSION,
) -> str:
    """Compute a deterministic SHA-256 fingerprint over all material benchmark inputs."""
    if hasattr(rubric, "model_dump"):
        rubric_obj: Any = rubric.model_dump(mode="json")
    elif isinstance(rubric, Mapping):
        rubric_obj = dict(rubric)
    else:
        rubric_obj = str(rubric or "")

    payload = {
        "case_id": case_id,
        "candidate_answer": candidate_answer,
        "question": question,
        "rubric": rubric_obj,
        "evidence_context": list(evidence_context) if evidence_context else [],
        "prompt_version": prompt_version,
        "model_id": model_id,
        "generation_config": dict(generation_config or {}),
        "schema_version": schema_version,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=True, default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class BenchmarkDerivedOutcome(BaseModel):
    """Benchmark-only qualitative classification derived strictly from SemanticEvaluationResult."""

    derived_score: float = Field(..., ge=0.0, le=10.0)
    derived_tier: str  # 'strong' | 'mid' | 'weak'
    is_abstention: bool = False
    has_contradiction: bool = False
    has_impl_grounding: bool = False
    has_unsupported_claim: bool = False
    has_mixed_claim_separation: bool = False
    follow_up_recommended: bool = False
    follow_up_action: str = "none"


def derive_benchmark_outcomes_from_semantic(
    result: SemanticEvaluationResult,
) -> BenchmarkDerivedOutcome:
    """Transparently project SemanticEvaluationResult onto benchmark comparison categories.

    This helper is strictly for benchmark comparison reporting; official application
    scores remain governed solely by FactCheckingEvaluator until Phase 8D.3+ approval.
    """
    has_contra = bool(result.contradictions) or any(
        ca.verdict == SemanticVerdict.CONTRADICTED for ca in result.claim_assessments
    )
    has_impl = (
        any(
            ca.verdict == SemanticVerdict.SUPPORTED_IMPLEMENTATION
            for ca in result.claim_assessments
        )
        and not has_contra
    )
    has_unsupp = any(ca.verdict == SemanticVerdict.UNSUPPORTED for ca in result.claim_assessments)
    has_uncertain = any(
        ca.verdict == SemanticVerdict.UNCERTAIN_STATEMENT for ca in result.claim_assessments
    )
    has_mixed = (
        any(
            ca.verdict
            in (
                SemanticVerdict.SUPPORTED_IMPLEMENTATION,
                SemanticVerdict.SUPPORTED_DOCUMENTATION,
            )
            for ca in result.claim_assessments
        )
        and (has_contra or has_unsupp or has_uncertain)
    )
    is_abstention = bool(
        result.confidence_status == EvaluationConfidence.INSUFFICIENT_EVIDENCE
        and result.claim_assessments
        and all(
            ca.verdict == SemanticVerdict.INSUFFICIENT_EVIDENCE
            for ca in result.claim_assessments
        )
    )

    weighted_norm = (
        0.15 * float(result.answer_relevance)
        + 0.45 * float(result.technical_correctness)
        + 0.25 * float(result.reasoning_quality)
        + 0.15 * float(result.completeness)
    )
    score = round(weighted_norm * 10.0, 2)

    if has_contra or result.answer_relevance < 0.25:
        score = min(score, 4.5)
    elif has_uncertain and not has_impl:
        score = min(score, 4.8)
    elif has_unsupp:
        score = min(score, 7.2)

    tier = "strong" if score >= 7.5 else ("mid" if score >= 5.0 else "weak")
    return BenchmarkDerivedOutcome(
        derived_score=score,
        derived_tier=tier,
        is_abstention=is_abstention,
        has_contradiction=has_contra,
        has_impl_grounding=has_impl,
        has_unsupported_claim=has_unsupp,
        has_mixed_claim_separation=has_mixed,
        follow_up_recommended=result.follow_up_recommended,
        follow_up_action=result.recommended_follow_up_action.value,
    )
