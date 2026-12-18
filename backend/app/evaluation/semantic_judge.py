"""Bounded Gemini Semantic Judge, Response Validator, and Shadow Mode Controller.

Implements evidence-grounded semantic assessment in SHADOW MODE (Phase 8D.2).
Official candidate scores, rubric weights, coverage status, and LangGraph
progression remain strictly controlled by the deterministic evaluation engine.
"""

from __future__ import annotations

import asyncio
import atexit
import logging
import re
import threading
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal, cast

from pydantic import BaseModel, Field, field_validator

from backend.app.core.config import settings
from backend.app.evaluation.evaluator import _is_pure_uncertainty, normalize_context_chunks
from backend.app.evaluation.hybrid import (
    DeterministicEvaluationStrategy,
    EvaluationStrategy,
    FollowUpAction,
    SemanticClaimAssessment,
    SemanticEvaluationRequest,
    SemanticEvaluationResult,
    SemanticJudgeMetrics,
    SemanticVerdict,
    ShadowComparisonRecord,
    build_semantic_evaluation_request,
    map_semantic_verdict_to_claim_outcome,
    validate_unit_interval_score,
)
from backend.app.evaluation.models import (
    ClaimCategory,
    ClaimVerdict,
    EnhancedEvaluationResult,
    EvaluationConfidence,
    EvaluationMode,
    EvidenceBasis,
    SemanticReviewReason,
)
from backend.app.evaluation.prompts import (
    SEMANTIC_JUDGE_SYSTEM_PROMPT,
    build_semantic_judge_prompt,
)
from backend.app.interview.engine.models import (
    ContextChunkRef,
    EvaluationRubric,
    GeneratedQuestion,
)
from backend.app.llm.base import BaseLLMProvider
from backend.app.llm.exceptions import (
    GeminiAPIError,
    GeminiAuthError,
    GeminiQuotaExceededError,
    GeminiResponseError,
    GeminiTimeoutError,
)
from backend.app.llm.gemini import GeminiLLMProvider
from backend.app.llm.models import LLMRequest
from backend.app.rag.evidence_selection import is_doc_file, is_import_only_chunk

logger = logging.getLogger(__name__)

_JUDGE_BRIDGE_EXECUTOR = ThreadPoolExecutor(
    max_workers=4,
    thread_name_prefix="grillme-judge-bridge",
)
atexit.register(lambda: _JUDGE_BRIDGE_EXECUTOR.shutdown(wait=False))


def _run_judge_coro_sync(coro: Any) -> Any:
    """Execute an async judge coroutine safely from synchronous LangGraph nodes."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    future = _JUDGE_BRIDGE_EXECUTOR.submit(asyncio.run, coro)
    return future.result()


_MAX_SUBCLAIMS_PER_PARENT = 3
SEMANTIC_JUDGE_SCHEMA_VERSION = "8d3b.schema.v1"


class ProviderAvailabilityGuard:
    """Thread-safe transient-outage cooldown guard strictly for optional shadow evaluation.

    Temporarily suppresses repeated optional semantic shadow calls after consecutive
    upstream 5xx/429/timeout failures without ever altering deterministic scoring,
    blocking question generation, or permanently disabling the provider.
    """

    def __init__(
        self,
        failure_threshold: int = 3,
        cooldown_seconds: float = 60.0,
    ) -> None:
        self.failure_threshold = max(1, int(failure_threshold))
        self.cooldown_seconds = max(1.0, float(cooldown_seconds))
        self._lock = threading.Lock()
        self._consecutive_failures = 0
        self._suppressed_until: float = 0.0

    def is_suppressed(self, now: float | None = None) -> bool:
        """Return True only while an active cooldown window is open."""
        curr = time.monotonic() if now is None else float(now)
        with self._lock:
            if self._suppressed_until <= 0.0:
                return False
            if curr < self._suppressed_until:
                return True
            # Cooldown expired: allow a half-open probe automatically
            self._suppressed_until = 0.0
            self._consecutive_failures = max(0, self.failure_threshold - 1)
            return False

    def record_success(self) -> None:
        """Close any cooldown and reset consecutive failure count after healthy response."""
        with self._lock:
            self._consecutive_failures = 0
            self._suppressed_until = 0.0

    def record_transient_failure(self, now: float | None = None) -> None:
        """Record a transient upstream outage/rate-limit/timeout failure."""
        curr = time.monotonic() if now is None else float(now)
        with self._lock:
            self._consecutive_failures += 1
            if self._consecutive_failures >= self.failure_threshold:
                self._suppressed_until = curr + self.cooldown_seconds

    def reset(self) -> None:
        """Reset guard state cleanly."""
        with self._lock:
            self._consecutive_failures = 0
            self._suppressed_until = 0.0

_ANCHOR_TEXT = (
    "0.00 = absent or completely incorrect, "
    "0.25 = substantially incorrect, "
    "0.50 = partially correct, "
    "0.75 = mostly correct, "
    "1.00 = fully correct"
)


class GeminiSemanticClaimPayload(BaseModel):
    """Strict Gemini JSON output contract for one claim or sub-claim assessment (no CoT)."""

    claim_id: str = Field(
        ...,
        min_length=1,
        max_length=32,
        description="Parent claim ID (e.g. 'c1') or sub-claim ID (e.g. 'c1_a', 'c1.1').",
    )
    parent_claim_id: str | None = Field(
        default=None,
        max_length=32,
        description="Original extracted claim ID ('c1'..'c10') when splitting mixed claims.",
    )
    statement: str = Field(
        ...,
        min_length=1,
        max_length=280,
        description="Exact candidate answer excerpt or faithful clause assessed.",
    )
    category: ClaimCategory = Field(default=ClaimCategory.IMPLEMENTATION)
    verdict: SemanticVerdict = Field(default=SemanticVerdict.INSUFFICIENT_EVIDENCE)
    evidence_ids: list[str] = Field(
        default_factory=list,
        max_length=6,
        description="Authoritative evidence IDs ('ev_1'..'ev_6') backing ONLY this proposition.",
    )
    justification: str = Field(
        ...,
        min_length=1,
        max_length=260,
        description="Concise evidence-linked rationale without chain-of-thought.",
    )
    ambiguity: str | None = Field(default=None, max_length=160)


class GeminiSemanticJudgePayload(BaseModel):
    """Bounded structured response schema requested from Gemini semantic evaluation."""

    answer_relevance: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description=(
            "Normalized float strictly in [0.0, 1.0] measuring how directly the answer "
            f"addresses the interview question ({_ANCHOR_TEXT}). Never use 0-5 or 0-10."
        ),
    )
    conceptual_assessment: str = Field(..., min_length=1, max_length=260)
    technical_correctness: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description=(
            "Normalized float strictly in [0.0, 1.0] measuring technical and repository "
            f"factual accuracy ({_ANCHOR_TEXT}). Never use 0-5 or 0-10."
        ),
    )
    reasoning_quality: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description=(
            "Normalized float strictly in [0.0, 1.0] measuring depth of engineering "
            f"trade-off and mechanism reasoning ({_ANCHOR_TEXT}). Never use 0-5 or 0-10."
        ),
    )
    completeness: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description=(
            "Normalized float strictly in [0.0, 1.0] measuring coverage of expected "
            f"rubric points ({_ANCHOR_TEXT}). Never use 0-5 or 0-10."
        ),
    )
    claim_assessments: list[GeminiSemanticClaimPayload] = Field(
        default_factory=list, max_length=12
    )
    missing_key_points: list[str] = Field(default_factory=list, max_length=5)
    contradictions: list[str] = Field(default_factory=list, max_length=5)
    clarification_required: bool = Field(
        default=False,
        description="True only when candidate wording is ambiguous and needs clarification.",
    )
    clarification_objective: str | None = Field(default=None, max_length=220)
    recommended_follow_up_action: FollowUpAction = Field(
        default=FollowUpAction.NONE,
        description="Advisory next-step tag based on gaps, contradictions, or depth.",
    )
    feedback: str = Field(..., min_length=1, max_length=400)
    uncertainty_reasons: list[SemanticReviewReason] = Field(default_factory=list, max_length=6)
    confidence_status: EvaluationConfidence = Field(
        default=EvaluationConfidence.PARTIAL_CONFIDENCE
    )

    @field_validator(
        "answer_relevance",
        "technical_correctness",
        "reasoning_quality",
        "completeness",
        mode="before",
    )
    @classmethod
    def check_normalized_scores(cls, value: Any) -> float:
        return validate_unit_interval_score(value)


def resolve_evaluation_mode(mode_value: str | EvaluationMode | None = None) -> EvaluationMode:
    """Resolve active EvaluationMode safely, blocking unsupported hybrid activation."""
    raw = (
        mode_value.value
        if isinstance(mode_value, EvaluationMode)
        else str(mode_value or settings.evaluation_mode or EvaluationMode.DETERMINISTIC.value)
    ).strip().lower()

    if raw == EvaluationMode.SHADOW.value:
        return EvaluationMode.SHADOW
    if raw == EvaluationMode.HYBRID.value:
        logger.warning(
            "EVALUATION_MODE='hybrid' is not enabled in Phase 8D.2; "
            "falling back safely to deterministic mode."
        )
        return EvaluationMode.DETERMINISTIC
    return EvaluationMode.DETERMINISTIC


_CONTRAST_OR_HEDGING_RE = re.compile(
    r"\b(?:without|rather than|instead of|don't|do not|isn't|is not|aren't|didn't|"
    r"not sure|i think|maybe|probably|roughly|approximately)\b",
    re.IGNORECASE,
)
# Real-world quantitative scale, SLA, or multi-region/custom-model assertions
# (intentionally avoids matching static code config like timeout 30s, dimension 384, or HTTP 404).
_MEASURED_PERF_OR_INFRA_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?\s*(?:million|billion|thousand|k\b|m\b)\s*"
    r"(?:(?:concurrent|parallel|simultaneous|active)\s+)?"
    r"(?:users?|tasks?|requests?|connections?|jobs?|records?|events?)\b|"
    r"\b\d+(?:\.\d+)?\s*(?:concurrent\s+(?:users?|tasks?|requests?|connections?)|"
    r"rps|qps|pages\s+per\s+second|requests?\s+per\s+second|tx/s)\b|"
    r"\b99(?:\.\d+)?%\s*(?:sla|uptime|availability)\b|"
    r"\bdeployed\s+(?:globally|across\s+(?:multiple|\d+)\s+regions?)|"
    r"\bcustom\s+trained\s+(?:models?|warehouse\s+models?|llm)\b)",
    re.IGNORECASE,
)


class SemanticReviewRouter:
    """Explicit routing policy selecting answers eligible for shadow semantic judgment."""

    @staticmethod
    def should_evaluate(
        *,
        mode: EvaluationMode,
        candidate_answer: str,
        deterministic_result: EnhancedEvaluationResult,
        routing_policy: str = "selective",
    ) -> tuple[bool, str]:
        """Decide whether to invoke the semantic judge and return a machine-readable reason."""
        if mode == EvaluationMode.DETERMINISTIC:
            return False, "disabled"

        cleaned = (candidate_answer or "").strip()
        if not cleaned:
            return False, "skipped:empty_answer"

        policy = (routing_policy or "selective").strip().lower()
        if policy == "benchmark_all":
            return True, "executed:benchmark_all"

        ans_lower = cleaned.lower()
        all_uncertain = _is_pure_uncertainty(ans_lower) or (
            bool(deterministic_result.claims)
            and all(c.polarity == "uncertain" for c in deterministic_result.claims)
        )
        if all_uncertain:
            return False, "skipped:pure_uncertainty"

        sim = deterministic_result.relevance_similarity
        acc_score = (
            deterministic_result.dimensions.technical_accuracy.score
            if deterministic_result.dimensions
            else 3.0
        )
        has_supported = any(
            v.verdict == ClaimVerdict.SUPPORTED for v in deterministic_result.verifications
        )
        has_contradicted = bool(deterministic_result.discrepancies)
        if (
            acc_score <= 1.5
            and not has_supported
            and not has_contradicted
            and sim is not None
            and sim < 0.18
        ):
            return False, "skipped:clear_off_topic"

        reasons = [r.value for r in deterministic_result.semantic_review_reasons]
        if (
            deterministic_result.semantic_review_required
            or deterministic_result.confidence_status
            in (
                EvaluationConfidence.SEMANTIC_REVIEW_REQUIRED,
                EvaluationConfidence.INSUFFICIENT_EVIDENCE,
                EvaluationConfidence.PARTIAL_CONFIDENCE,
            )
        ):
            detail = (
                ",".join(reasons[:3])
                if reasons
                else deterministic_result.confidence_status.value
            )
            return True, f"executed:{detail}"

        has_unsupported_basis = any(
            v.evidence_basis == EvidenceBasis.UNSUPPORTED
            for v in deterministic_result.verifications
        )
        has_mixed_verdicts = has_supported and any(
            v.verdict != ClaimVerdict.SUPPORTED for v in deterministic_result.verifications
        )
        if has_unsupported_basis or has_mixed_verdicts:
            return True, "executed:mixed_or_unsupported_claim"

        if _MEASURED_PERF_OR_INFRA_RE.search(cleaned):
            return True, "executed:unverified_performance_or_scale_claim"

        if _CONTRAST_OR_HEDGING_RE.search(ans_lower):
            return True, "executed:negation_or_hedging_pattern"

        return False, "skipped:high_confidence_straightforward"


def _statement_tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9_]{3,}", (text or "").lower())}


def _statement_grounded_in_answer(statement: str, candidate_answer: str) -> bool:
    """Verify claim text paraphrases or slices candidate_answer rather than inventing content."""
    s_clean = (statement or "").strip().lower()
    a_clean = (candidate_answer or "").strip().lower()
    if not s_clean or not a_clean:
        return False
    if s_clean in a_clean:
        return True
    s_toks = _statement_tokens(s_clean)
    a_toks = _statement_tokens(a_clean)
    if not s_toks:
        return True
    overlap = len(s_toks & a_toks) / len(s_toks)
    return overlap >= 0.4


def _resolve_parent_claim_id(
    ca: GeminiSemanticClaimPayload,
    extracted_claim_ids: set[str],
) -> str:
    """Resolve authoritative parent claim identifier from explicit parent_claim_id or claim_id."""
    if ca.parent_claim_id:
        return ca.parent_claim_id.strip()
    cid = ca.claim_id.strip()
    if cid in extracted_claim_ids or not extracted_claim_ids:
        return cid
    # Support common sub-claim notation ('c1.1', 'c1_a', 'c1-2') referencing an existing parent
    base = re.split(r"[._-]", cid, maxsplit=1)[0]
    if base in extracted_claim_ids:
        return base
    return cid


def _jaccard_overlap(stmt_a: str, stmt_b: str) -> float:
    ta = _statement_tokens(stmt_a)
    tb = _statement_tokens(stmt_b)
    if not ta or not tb:
        return 1.0 if stmt_a.strip().lower() == stmt_b.strip().lower() else 0.0
    return len(ta & tb) / len(ta | tb)


def _derive_advisory_follow_up(
    payload: GeminiSemanticJudgePayload,
    claims: list[SemanticClaimAssessment],
) -> tuple[bool, FollowUpAction]:
    """Derive explicit advisory follow-up flag/action from semantic outcomes."""
    action = payload.recommended_follow_up_action
    has_contra = bool(payload.contradictions) or any(
        ca.verdict == SemanticVerdict.CONTRADICTED for ca in claims
    )
    has_unsupported = any(ca.verdict == SemanticVerdict.UNSUPPORTED for ca in claims)
    has_uncertain = any(ca.verdict == SemanticVerdict.UNCERTAIN_STATEMENT for ca in claims)

    if action == FollowUpAction.NONE:
        if has_contra:
            action = FollowUpAction.RECONCILE_CONTRADICTION
        elif payload.answer_relevance < 0.25:
            action = FollowUpAction.REDIRECT_OFF_TOPIC
        elif has_unsupported:
            action = FollowUpAction.REQUEST_EVIDENCE
        elif payload.clarification_required or has_uncertain:
            action = FollowUpAction.CLARIFY_AMBIGUITY
        elif payload.technical_correctness < 0.6 or payload.completeness < 0.5:
            action = FollowUpAction.PROBE_MISSING_DETAIL

    recommended = bool(
        payload.clarification_required
        or action
        in (
            FollowUpAction.CLARIFY_AMBIGUITY,
            FollowUpAction.RECONCILE_CONTRADICTION,
            FollowUpAction.REQUEST_EVIDENCE,
            FollowUpAction.PROBE_MISSING_DETAIL,
            FollowUpAction.REDIRECT_OFF_TOPIC,
        )
    )
    return recommended, action


def validate_semantic_evaluation(
    payload: GeminiSemanticJudgePayload,
    request: SemanticEvaluationRequest,
    context_chunks: Sequence[ContextChunkRef | dict[str, Any]] | None = None,
    *,
    expected_version: Mapping[str, Any] | None = None,
) -> tuple[bool, SemanticEvaluationResult | None, list[str]]:
    """Strictly validate untrusted semantic judge JSON against authoritative app state."""
    errors: list[str] = []

    if expected_version and request.repository_version:
        exp_hash = expected_version.get("content_hash")
        req_hash = request.repository_version.get("content_hash")
        if exp_hash and req_hash and str(exp_hash) != str(req_hash):
            errors.append("repository_version_mismatch:content_hash")
        exp_fp = expected_version.get("index_fingerprint")
        req_fp = request.repository_version.get("index_fingerprint")
        if exp_fp and req_fp and str(exp_fp) != str(req_fp):
            errors.append("repository_version_mismatch:index_fingerprint")

    allowed_ev_map: dict[str, dict[str, Any]] = {
        str(ev["evidence_id"]): dict(ev)
        for ev in request.selected_evidence
        if isinstance(ev, dict) and ev.get("evidence_id")
    }
    normalized_chunks = normalize_context_chunks(context_chunks)
    chunk_by_id: dict[str, ContextChunkRef] = {
        f"ev_{idx}": ch for idx, ch in enumerate(normalized_chunks[:6], start=1)
    }

    extracted_claim_ids = {
        str(cl["claim_id"])
        for cl in request.extracted_claims
        if isinstance(cl, dict) and cl.get("claim_id")
    }
    max_allowed_claims = max(len(request.extracted_claims), 1) * _MAX_SUBCLAIMS_PER_PARENT
    if len(payload.claim_assessments) > max_allowed_claims or len(payload.claim_assessments) > 12:
        errors.append("excess_claim_assessments")

    seen_exact_cids: set[str] = set()
    parent_statements: dict[str, list[str]] = {}
    parent_counts: dict[str, int] = {}
    validated_claims: list[SemanticClaimAssessment] = []
    resolved_citations: list[dict[str, Any]] = []
    seen_resolved_ids: set[str] = set()

    for ca in payload.claim_assessments:
        parent_cid = _resolve_parent_claim_id(ca, extracted_claim_ids)
        if extracted_claim_ids and parent_cid not in extracted_claim_ids:
            errors.append(f"invalid_claim_id:{ca.claim_id}")
            continue

        # Reject duplicate claim_id unless caller split a parent via parent_claim_id
        if ca.claim_id in seen_exact_cids and ca.parent_claim_id is None:
            errors.append(f"duplicate_claim_assessment:{ca.claim_id}")
            continue
        seen_exact_cids.add(ca.claim_id)

        count_for_parent = parent_counts.get(parent_cid, 0) + 1
        if count_for_parent > _MAX_SUBCLAIMS_PER_PARENT:
            errors.append(f"excess_subclaims_for_parent:{parent_cid}")
            continue

        existing_stmts = parent_statements.setdefault(parent_cid, [])
        if any(_jaccard_overlap(ca.statement, prev) >= 0.85 for prev in existing_stmts):
            errors.append(f"duplicate_claim_assessment:{parent_cid}")
            continue
        existing_stmts.append(ca.statement)
        parent_counts[parent_cid] = count_for_parent

        if not _statement_grounded_in_answer(ca.statement, request.candidate_answer):
            errors.append(f"fabricated_claim_statement:{ca.claim_id}")
            continue

        bad_ev_ids = [eid for eid in ca.evidence_ids if eid not in allowed_ev_map]
        if bad_ev_ids:
            errors.append(f"invalid_evidence_id:{','.join(bad_ev_ids)}")
            continue

        verdict = ca.verdict
        ambiguity = ca.ambiguity

        # Source-type and proposition-level integrity enforcement
        if verdict == SemanticVerdict.SUPPORTED_IMPLEMENTATION:
            if not ca.evidence_ids:
                verdict = SemanticVerdict.INSUFFICIENT_EVIDENCE
                ambiguity = ambiguity or "downgraded_no_cited_evidence_id"
            elif _MEASURED_PERF_OR_INFRA_RE.search(ca.statement):
                # Code chunks verify implementation, not unmeasured external SLA/RPS benchmarks
                cited_blobs = " ".join(
                    str(allowed_ev_map[eid].get("snippet") or "").lower()
                    for eid in ca.evidence_ids
                )
                if not _MEASURED_PERF_OR_INFRA_RE.search(cited_blobs):
                    verdict = SemanticVerdict.UNSUPPORTED
                    ambiguity = ambiguity or "downgraded_unmeasured_benchmark_claim"
            else:
                all_doc = all(
                    allowed_ev_map[eid].get("source_type") == "documentation"
                    or is_doc_file(str(allowed_ev_map[eid].get("file_path") or ""))
                    for eid in ca.evidence_ids
                )
                all_import_only = all(
                    (eid in chunk_by_id)
                    and is_import_only_chunk(
                        chunk_by_id[eid].content,
                        symbol_name=chunk_by_id[eid].symbol_name,
                        file_path=chunk_by_id[eid].file_path,
                    )
                    for eid in ca.evidence_ids
                )
                if all_doc:
                    verdict = SemanticVerdict.SUPPORTED_DOCUMENTATION
                    ambiguity = ambiguity or "downgraded_doc_only_source"
                elif all_import_only:
                    verdict = SemanticVerdict.PARTIALLY_SUPPORTED
                    ambiguity = ambiguity or "downgraded_import_only_snippet"

        _, basis = map_semantic_verdict_to_claim_outcome(verdict)
        canonical_sub_id = f"{parent_cid}.{count_for_parent}"
        effective_ev_ids = (
            []
            if verdict
            in (
                SemanticVerdict.UNSUPPORTED,
                SemanticVerdict.UNCERTAIN_STATEMENT,
                SemanticVerdict.INSUFFICIENT_EVIDENCE,
            )
            else list(dict.fromkeys(ca.evidence_ids))
        )
        validated_claims.append(
            SemanticClaimAssessment(
                claim_id=ca.claim_id if count_for_parent == 1 else canonical_sub_id,
                parent_claim_id=parent_cid,
                sub_claim_id=canonical_sub_id,
                statement=ca.statement[:280],
                category=ca.category,
                verdict=verdict,
                evidence_basis=basis,
                evidence_ids=effective_ev_ids,
                justification=ca.justification[:280],
                explanation=ca.justification[:280],
                ambiguity=ambiguity,
            )
        )

        for eid in effective_ev_ids:
            if eid not in seen_resolved_ids:
                seen_resolved_ids.add(eid)
                ev_meta = allowed_ev_map[eid]
                resolved_citations.append(
                    {
                        "evidence_id": eid,
                        "file_path": ev_meta.get("file_path"),
                        "start_line": ev_meta.get("start_line"),
                        "end_line": ev_meta.get("end_line"),
                        "symbol_name": ev_meta.get("symbol_name"),
                        "source_type": ev_meta.get("source_type"),
                    }
                )

    if errors:
        return False, None, list(dict.fromkeys(errors))

    fu_recommended, fu_action = _derive_advisory_follow_up(payload, validated_claims)

    result = SemanticEvaluationResult(
        answer_relevance=payload.answer_relevance,
        conceptual_assessment=payload.conceptual_assessment[:280],
        conceptual_correctness=payload.technical_correctness,
        technical_correctness=payload.technical_correctness,
        reasoning_quality=payload.reasoning_quality,
        technical_reasoning_quality=payload.reasoning_quality,
        completeness=payload.completeness,
        claim_assessments=validated_claims,
        evidence_references=[c["evidence_id"] for c in resolved_citations],
        resolved_citations=resolved_citations,
        missing_key_points=[p[:200] for p in payload.missing_key_points[:5]],
        missing_reasoning=[p[:200] for p in payload.missing_key_points[:5]],
        contradictions=[c[:220] for c in payload.contradictions[:5]],
        clarification_required=payload.clarification_required,
        clarification_objective=(
            payload.clarification_objective[:220] if payload.clarification_objective else None
        ),
        clarification_reason=(
            payload.clarification_objective[:220] if payload.clarification_objective else None
        ),
        recommended_follow_up_action=fu_action,
        follow_up_recommended=fu_recommended,
        feedback=payload.feedback[:420],
        candidate_facing_feedback=payload.feedback[:420],
        uncertainty_reasons=list(dict.fromkeys(payload.uncertainty_reasons))[:6],
        confidence_status=payload.confidence_status,
    )
    return True, result, []


class GeminiSemanticJudge:
    """Bounded semantic evaluator for Shadow Mode with strict attempt & outage guards."""

    def __init__(
        self,
        llm_provider: BaseLLMProvider | None,
        timeout_seconds: float | None = None,
        max_output_tokens: int | None = None,
        max_transport_retries: int | None = None,
        availability_guard: ProviderAvailabilityGuard | None = None,
    ) -> None:
        self.llm_provider = llm_provider
        self.timeout_seconds = (
            float(timeout_seconds)
            if timeout_seconds is not None
            else float(settings.semantic_evaluation_timeout_seconds)
        )
        self.max_output_tokens = (
            int(max_output_tokens)
            if max_output_tokens is not None
            else int(settings.semantic_evaluation_max_output_tokens)
        )
        self.max_transport_retries = max(
            0,
            int(
                settings.semantic_evaluation_max_retries
                if max_transport_retries is None
                else max_transport_retries
            ),
        )
        self.availability_guard = availability_guard or ProviderAvailabilityGuard()

    def is_temporarily_unavailable(self) -> bool:
        """Return True when transient outage cooldown suppresses optional shadow checks."""
        return self.availability_guard.is_suppressed()

    def _effective_retry_budget(self) -> int:
        """Respect caller/provider retry limits while avoiding nested or unbounded retries."""
        if isinstance(self.llm_provider, GeminiLLMProvider):
            return min(self.max_transport_retries, max(0, int(self.llm_provider.max_retries)))
        return self.max_transport_retries

    def _has_local_credentials(self) -> bool:
        """Check local provider availability without firing an extra HTTP health-check."""
        if self.llm_provider is None:
            return False
        if isinstance(self.llm_provider, GeminiLLMProvider):
            return bool(self.llm_provider.api_key and self.llm_provider.api_key.strip())
        return True

    async def aassess(
        self,
        request: SemanticEvaluationRequest,
        context_chunks: Sequence[ContextChunkRef | dict[str, Any]] | None = None,
        *,
        expected_version: Mapping[str, Any] | None = None,
    ) -> tuple[SemanticEvaluationResult | None, SemanticJudgeMetrics, str, str | None]:
        """Run bounded structured semantic judgment and validate strictly."""
        t0 = time.perf_counter()
        provider_name = type(self.llm_provider).__name__ if self.llm_provider else "none"
        provider_model = str(getattr(self.llm_provider, "model", "") or "")
        metrics = SemanticJudgeMetrics(
            provider=provider_name,
            model=provider_model,
            schema_version=SEMANTIC_JUDGE_SCHEMA_VERSION,
        )

        if not self._has_local_credentials() or self.llm_provider is None:
            metrics.failure_category = "provider_not_configured"
            metrics.latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            return None, metrics, "error", "provider_not_configured"

        if self.is_temporarily_unavailable():
            metrics.failure_category = "provider_cooldown"
            metrics.latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            return None, metrics, "skipped", "provider_cooldown"

        wall_budget = max(0.2, float(self.timeout_seconds))
        prompt = build_semantic_judge_prompt(request)
        llm_req = LLMRequest(
            prompt=prompt,
            system_instruction=SEMANTIC_JUDGE_SYSTEM_PROMPT,
            temperature=0.1,
            max_tokens=self.max_output_tokens,
            schema_version=SEMANTIC_JUDGE_SCHEMA_VERSION,
            max_retries_override=self._effective_retry_budget(),
            wall_deadline_seconds=wall_budget,
        )

        def _populate_usage_from_obj(usage_obj: Any) -> None:
            if usage_obj is not None and bool(getattr(usage_obj, "has_usage_metadata", False)):
                metrics.token_usage_available = True
                metrics.prompt_tokens = getattr(usage_obj, "prompt_tokens", None)
                metrics.completion_tokens = getattr(usage_obj, "completion_tokens", None)
                metrics.thinking_tokens = getattr(usage_obj, "thinking_tokens", None)
                metrics.cached_tokens = getattr(usage_obj, "cached_tokens", None)
                metrics.total_tokens = getattr(usage_obj, "total_tokens", None)

        metrics.logical_requests = 1
        try:
            payload, llm_resp = await asyncio.wait_for(
                self.llm_provider.generate_structured(llm_req, GeminiSemanticJudgePayload),
                timeout=wall_budget,
            )
        except (TimeoutError, GeminiTimeoutError):
            self.availability_guard.record_transient_failure()
            metrics.http_attempts = int(getattr(self.llm_provider, "last_http_attempts", 1) or 1)
            metrics.retry_count = max(0, metrics.http_attempts - 1)
            metrics.failure_category = "semantic_judge_timeout"
            metrics.latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            return None, metrics, "error", "semantic_judge_timeout"
        except GeminiResponseError as exc:
            metrics.http_attempts = int(
                getattr(exc, "http_attempts", getattr(self.llm_provider, "last_http_attempts", 1))
                or 1
            )
            metrics.retry_count = max(0, metrics.http_attempts - 1)
            metrics.model = str(getattr(exc, "model", None) or metrics.model)
            metrics.http_status = getattr(exc, "http_status", None)
            metrics.finish_reason = getattr(exc, "finish_reason", None)
            metrics.truncation_detected = metrics.finish_reason == "MAX_TOKENS"
            metrics.schema_version = (
                getattr(exc, "schema_version", None) or SEMANTIC_JUDGE_SCHEMA_VERSION
            )
            metrics.validation_errors = list(getattr(exc, "validation_errors", None) or [])[:8]
            metrics.failure_category = (
                getattr(exc, "failure_category", None) or "GeminiResponseError"
            )
            _populate_usage_from_obj(getattr(exc, "usage", None))
            metrics.latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            return None, metrics, "error", type(exc).__name__
        except GeminiAuthError as exc:
            metrics.http_attempts = int(
                getattr(
                    exc, "http_attempts", getattr(self.llm_provider, "last_http_attempts", 0)
                )
                or 0
            )
            metrics.http_status = getattr(exc, "http_status", None)
            metrics.failure_category = type(exc).__name__
            metrics.latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            return None, metrics, "error", f"{type(exc).__name__}"
        except GeminiQuotaExceededError as exc:
            self.availability_guard.record_transient_failure()
            metrics.http_attempts = int(
                getattr(
                    exc, "http_attempts", getattr(self.llm_provider, "last_http_attempts", 1)
                )
                or 1
            )
            metrics.retry_count = max(0, metrics.http_attempts - 1)
            metrics.http_status = getattr(exc, "http_status", 429)
            metrics.failure_category = "rate_limit_exceeded"
            metrics.latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            return None, metrics, "error", "rate_limit_exceeded"
        except GeminiAPIError as exc:
            metrics.http_attempts = int(
                getattr(
                    exc, "http_attempts", getattr(self.llm_provider, "last_http_attempts", 1)
                )
                or 1
            )
            metrics.retry_count = max(0, metrics.http_attempts - 1)
            metrics.http_status = getattr(exc, "status_code", getattr(exc, "http_status", None))
            if metrics.http_status in (500, 502, 503, 504) or metrics.http_status is None:
                self.availability_guard.record_transient_failure()
            metrics.failure_category = type(exc).__name__
            metrics.latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            return None, metrics, "error", type(exc).__name__
        except Exception as exc:
            metrics.http_attempts = int(
                getattr(
                    exc, "http_attempts", getattr(self.llm_provider, "last_http_attempts", 1)
                )
                or 1
            )
            metrics.retry_count = max(0, metrics.http_attempts - 1)
            metrics.failure_category = type(exc).__name__
            metrics.latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            return None, metrics, "error", type(exc).__name__

        self.availability_guard.record_success()
        raw_dict = llm_resp.raw if isinstance(llm_resp.raw, dict) else {}
        req_attempts = raw_dict.get("_http_attempts")
        metrics.http_attempts = int(
            req_attempts
            if req_attempts is not None
            else (getattr(self.llm_provider, "last_http_attempts", 1) or 1)
        )
        metrics.retry_count = max(0, metrics.http_attempts - 1)
        metrics.model = llm_resp.model or metrics.model
        metrics.http_status = getattr(llm_resp, "http_status", None) or 200
        metrics.finish_reason = llm_resp.finish_reason
        metrics.truncation_detected = metrics.finish_reason == "MAX_TOKENS"
        if getattr(llm_resp.usage, "has_usage_metadata", False) or (
            isinstance(raw_dict.get("usageMetadata"), dict) and bool(raw_dict.get("usageMetadata"))
        ) or llm_resp.usage.total_tokens > 0 or llm_resp.usage.prompt_tokens > 0:
            metrics.token_usage_available = True
            metrics.prompt_tokens = llm_resp.usage.prompt_tokens
            metrics.completion_tokens = llm_resp.usage.completion_tokens
            metrics.thinking_tokens = getattr(llm_resp.usage, "thinking_tokens", 0)
            metrics.cached_tokens = getattr(llm_resp.usage, "cached_tokens", 0)
            metrics.total_tokens = llm_resp.usage.total_tokens
        metrics.latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        ok, validated, errs = validate_semantic_evaluation(
            payload,
            request,
            context_chunks=context_chunks,
            expected_version=expected_version,
        )
        if not ok or validated is None:
            metrics.failure_category = "application_validation_rejected"
            metrics.validation_errors = [
                {
                    "field_path": str(err.split(":", 1)[0])[:160],
                    "error_category": "application_validation_rejected",
                    "expected_constraint": str(err)[:160],
                    "schema_version": SEMANTIC_JUDGE_SCHEMA_VERSION,
                }
                for err in errs[:8]
            ]
            return None, metrics, "rejected", "; ".join(errs[:3])

        return validated, metrics, "valid", None

    async def _aassess_and_cleanup_loop_client(
        self,
        request: SemanticEvaluationRequest,
        context_chunks: Sequence[ContextChunkRef | dict[str, Any]] | None = None,
        *,
        expected_version: Mapping[str, Any] | None = None,
    ) -> tuple[SemanticEvaluationResult | None, SemanticJudgeMetrics, str, str | None]:
        try:
            return await self.aassess(
                request,
                context_chunks=context_chunks,
                expected_version=expected_version,
            )
        finally:
            close_loop_fn = getattr(self.llm_provider, "aclose_current_loop", None)
            if callable(close_loop_fn):
                try:
                    await close_loop_fn()
                except Exception:
                    pass

    def assess(
        self,
        request: SemanticEvaluationRequest,
        context_chunks: Sequence[ContextChunkRef | dict[str, Any]] | None = None,
        *,
        expected_version: Mapping[str, Any] | None = None,
    ) -> tuple[SemanticEvaluationResult | None, SemanticJudgeMetrics, str, str | None]:
        """Synchronously execute bounded semantic evaluation safely across sync/async threads."""
        return cast(
            tuple[SemanticEvaluationResult | None, SemanticJudgeMetrics, str, str | None],
            _run_judge_coro_sync(
                self._aassess_and_cleanup_loop_client(
                    request,
                    context_chunks=context_chunks,
                    expected_version=expected_version,
                )
            ),
        )


def build_shadow_comparison_record(
    *,
    deterministic_result: EnhancedEvaluationResult,
    routing_decision: Literal["disabled", "skipped", "executed"] | str,
    routing_reason: str,
    semantic_result: SemanticEvaluationResult | None = None,
    metrics: SemanticJudgeMetrics | None = None,
    validation_status: str = "skipped",
    failure_reason: str | None = None,
    interview_id: str | None = None,
    turn_index: int = 0,
    is_follow_up: bool = False,
    repository_version: Mapping[str, Any] | None = None,
) -> ShadowComparisonRecord:
    """Compile a bounded ShadowComparisonRecord comparing deterministic vs semantic outputs."""
    claim_disagreements: list[str] = []
    evidence_disagreement = False
    follow_up_disagreement = False

    if semantic_result is not None and validation_status == "valid":
        det_by_id = {v.claim_id: v for v in deterministic_result.verifications}
        for ca in semantic_result.claim_assessments:
            lookup_id = ca.parent_claim_id or ca.claim_id or ""
            det_v = det_by_id.get(lookup_id)
            mapped_verdict, mapped_basis = map_semantic_verdict_to_claim_outcome(ca.verdict)
            if det_v is not None and (
                det_v.verdict != mapped_verdict or det_v.evidence_basis != mapped_basis
            ):
                label = ca.sub_claim_id or ca.claim_id or lookup_id
                claim_disagreements.append(
                    f"{label}: det={det_v.verdict.value}/{det_v.evidence_basis} "
                    f"vs sem={ca.verdict}"
                )
                evidence_disagreement = True

        sem_has_impl = any(
            ca.verdict == SemanticVerdict.SUPPORTED_IMPLEMENTATION
            for ca in semantic_result.claim_assessments
        )
        if sem_has_impl != deterministic_result.grounded_in_evidence:
            evidence_disagreement = True

        follow_up_disagreement = (
            semantic_result.follow_up_recommended != deterministic_result.should_follow_up
        )

    m = metrics or SemanticJudgeMetrics()
    return ShadowComparisonRecord(
        interview_id=interview_id,
        turn_index=turn_index,
        is_follow_up=is_follow_up,
        repository_version=dict(repository_version or {}),
        routing_decision=routing_decision,
        routing_reason=routing_reason[:160],
        semantic_review_reasons=[r.value for r in deterministic_result.semantic_review_reasons],
        deterministic_overall_score=deterministic_result.overall_score,
        deterministic_correctness=deterministic_result.correctness,
        deterministic_grounded=deterministic_result.grounded_in_evidence,
        deterministic_should_follow_up=deterministic_result.should_follow_up,
        deterministic_confidence_status=deterministic_result.confidence_status.value,
        semantic_answer_relevance=(
            semantic_result.answer_relevance if semantic_result else None
        ),
        semantic_technical_correctness=(
            semantic_result.technical_correctness if semantic_result else None
        ),
        semantic_completeness=semantic_result.completeness if semantic_result else None,
        semantic_clarification_required=(
            semantic_result.clarification_required if semantic_result else None
        ),
        semantic_follow_up_recommended=(
            semantic_result.follow_up_recommended if semantic_result else None
        ),
        semantic_follow_up_action=(
            semantic_result.recommended_follow_up_action.value if semantic_result else None
        ),
        semantic_confidence_status=(
            semantic_result.confidence_status.value if semantic_result else None
        ),
        claim_disagreements=claim_disagreements[:12],
        evidence_disagreement=evidence_disagreement,
        follow_up_disagreement=follow_up_disagreement,
        validation_status=validation_status,
        provider=m.provider,
        model=m.model,
        latency_ms=m.latency_ms,
        token_usage_available=m.token_usage_available,
        prompt_tokens=m.prompt_tokens,
        completion_tokens=m.completion_tokens,
        thinking_tokens=m.thinking_tokens,
        cached_tokens=m.cached_tokens,
        total_tokens=m.total_tokens,
        http_status=m.http_status,
        finish_reason=m.finish_reason,
        failure_category=m.failure_category,
        schema_version=m.schema_version,
        truncation_detected=m.truncation_detected,
        validation_errors=list(m.validation_errors[:8]),
        logical_requests=m.logical_requests,
        http_attempts=m.http_attempts,
        retry_count=m.retry_count,
        failure_reason=failure_reason,
    )


class ShadowEvaluationStrategy(EvaluationStrategy):
    """Runs official deterministic scoring plus non-interfering selective semantic evaluation."""

    def __init__(
        self,
        deterministic_strategy: DeterministicEvaluationStrategy | None = None,
        semantic_judge: GeminiSemanticJudge | None = None,
        routing_policy: str = "selective",
    ) -> None:
        self.deterministic_strategy = deterministic_strategy or DeterministicEvaluationStrategy()
        self.semantic_judge = semantic_judge
        self.routing_policy = routing_policy
        self._thread_local = threading.local()

    @property
    def last_shadow_record(self) -> ShadowComparisonRecord | None:
        """Thread-local shadow diagnostic record from the latest evaluate call."""
        return cast(
            ShadowComparisonRecord | None,
            getattr(self._thread_local, "last_shadow_record", None),
        )

    @property
    def last_semantic_result(self) -> SemanticEvaluationResult | None:
        """Thread-local semantic evaluation result from the latest evaluate call."""
        return cast(
            SemanticEvaluationResult | None,
            getattr(self._thread_local, "last_semantic_result", None),
        )

    @property
    def mode(self) -> EvaluationMode:
        return EvaluationMode.SHADOW

    def evaluate_with_diagnostics(
        self,
        question: str | GeneratedQuestion,
        candidate_answer: str,
        context_chunks: Sequence[ContextChunkRef | dict[str, Any]] | None,
        rubric: EvaluationRubric | dict[str, Any] | None = None,
    ) -> tuple[
        EnhancedEvaluationResult,
        ShadowComparisonRecord | None,
        SemanticEvaluationResult | None,
    ]:
        """Evaluate deterministically and return request-local shadow diagnostics safely."""
        official = self.deterministic_strategy.evaluate(
            question=question,
            candidate_answer=candidate_answer,
            context_chunks=context_chunks,
            rubric=rubric,
        )
        official.evaluation_mode = EvaluationMode.SHADOW

        q_text = (
            question.question_text
            if isinstance(question, GeneratedQuestion)
            else str(question or "")
        )
        should_run, route_reason = SemanticReviewRouter.should_evaluate(
            mode=EvaluationMode.SHADOW,
            candidate_answer=candidate_answer,
            deterministic_result=official,
            routing_policy=self.routing_policy,
        )

        is_suppressed = bool(
            self.semantic_judge is not None
            and callable(getattr(self.semantic_judge, "is_temporarily_unavailable", None))
            and self.semantic_judge.is_temporarily_unavailable()
        )
        if not should_run or self.semantic_judge is None or is_suppressed:
            skip_reason = (
                "skipped:provider_cooldown"
                if (should_run and is_suppressed)
                else (route_reason if should_run is False else "skipped:no_semantic_judge")
            )
            record = build_shadow_comparison_record(
                deterministic_result=official,
                routing_decision="skipped",
                routing_reason=skip_reason,
                validation_status="skipped",
            )
            self._thread_local.last_semantic_result = None
            self._thread_local.last_shadow_record = record
            return official, record, None

        req = build_semantic_evaluation_request(
            question=q_text,
            candidate_answer=candidate_answer,
            context_chunks=context_chunks,
            deterministic_result=official,
            rubric=rubric,
            include_deterministic_findings=False,
        )
        sem_res, metrics, v_status, fail_reason = self.semantic_judge.assess(
            req,
            context_chunks=context_chunks,
        )
        record = build_shadow_comparison_record(
            deterministic_result=official,
            routing_decision="executed",
            routing_reason=route_reason,
            semantic_result=sem_res,
            metrics=metrics,
            validation_status=v_status,
            failure_reason=fail_reason,
        )
        self._thread_local.last_semantic_result = sem_res
        self._thread_local.last_shadow_record = record
        return official, record, sem_res

    def evaluate(
        self,
        question: str | GeneratedQuestion,
        candidate_answer: str,
        context_chunks: Sequence[ContextChunkRef | dict[str, Any]] | None,
        rubric: EvaluationRubric | dict[str, Any] | None = None,
    ) -> EnhancedEvaluationResult:
        """Evaluate deterministically, then execute selective shadow semantic judge safely."""
        official, _, _ = self.evaluate_with_diagnostics(
            question=question,
            candidate_answer=candidate_answer,
            context_chunks=context_chunks,
            rubric=rubric,
        )
        # Strict non-interference: official result remains 100% deterministic.
        return official


def export_shadow_comparisons(state_or_checkpoint: Mapping[str, Any] | Any) -> list[dict[str, Any]]:
    """Read-only exporter extracting bounded ShadowComparisonRecord dicts from state/checkpoint."""
    if state_or_checkpoint is None:
        return []
    raw_list: Any = None
    if isinstance(state_or_checkpoint, Mapping):
        if "shadow_comparisons" in state_or_checkpoint:
            raw_list = state_or_checkpoint.get("shadow_comparisons")
        elif "channel_values" in state_or_checkpoint and isinstance(
            state_or_checkpoint["channel_values"], Mapping
        ):
            raw_list = state_or_checkpoint["channel_values"].get("shadow_comparisons")
    elif hasattr(state_or_checkpoint, "values") and isinstance(
        state_or_checkpoint.values, Mapping
    ):
        raw_list = state_or_checkpoint.values.get("shadow_comparisons")

    if not isinstance(raw_list, list):
        return []

    exported: list[dict[str, Any]] = []
    for item in raw_list:
        if isinstance(item, ShadowComparisonRecord):
            exported.append(item.model_dump(mode="json"))
        elif isinstance(item, dict):
            try:
                exported.append(ShadowComparisonRecord.model_validate(item).model_dump(mode="json"))
            except Exception:
                continue
    return exported
