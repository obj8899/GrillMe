"""Targeted RAG search and fact-checking evaluation pipeline for GrillMe."""

import logging
from collections.abc import Sequence
from contextvars import ContextVar
from typing import Any

from backend.app.core.config import settings
from backend.app.evaluation.evaluator import (
    BaseEvaluator,
    FactCheckingEvaluator,
    normalize_context_chunks,
)
from backend.app.evaluation.hybrid import (
    SemanticEvaluationResult,
    ShadowComparisonRecord,
    build_semantic_evaluation_request,
)
from backend.app.evaluation.models import (
    EnhancedEvaluationResult,
    EvaluationMode,
    ExtractedClaim,
)
from backend.app.evaluation.semantic_judge import (
    GeminiSemanticJudge,
    SemanticReviewRouter,
    build_shadow_comparison_record,
    resolve_evaluation_mode,
)
from backend.app.interview.engine.models import (
    ContextChunkRef,
    EvaluationRubric,
    GeneratedQuestion,
)
from backend.app.rag.evidence_selection import (
    extract_mentioned_file_paths,
    select_diverse_evidence,
)
from backend.app.rag.exceptions import (
    EmptyQueryError,
    InvalidRepoIdentifierError,
    RepositoryNotIndexedError,
)
from backend.app.rag.models import SearchRequest
from backend.app.rag.services.retrieval_service import RetrievalService

logger = logging.getLogger(__name__)


def build_retrieval_query(
    question: str | GeneratedQuestion,
    candidate_answer: str,
    max_length: int = 400,
) -> str:
    """Construct a focused semantic search query from question and candidate answer.

    Extracts technical keywords and intent from both the interviewer's prompt and
    the candidate's response to target code chunks that can corroborate or refute
    the technical claims.
    """
    if isinstance(question, GeneratedQuestion):
        q_text = question.question_text
    else:
        q_text = str(question or "")

    clean_q = q_text.strip()
    clean_a = (candidate_answer or "").strip()

    if clean_q and clean_a:
        combined = f"{clean_q} {clean_a}"
    else:
        combined = clean_q or clean_a or "architecture implementation"

    # Truncate to reasonable query length while preserving full tokens
    if len(combined) > max_length:
        truncated = combined[:max_length]
        last_space = truncated.rfind(" ")
        if last_space > 0:
            return truncated[:last_space]
        return truncated

    return combined


class EvaluationPipeline:
    """Pipeline integrating repository-scoped RAG retrieval with the fact-checking evaluator.

    Attributes:
        retrieval_service: Injected RetrievalService instance for repository search.
        evaluator: Injected BaseEvaluator instance (defaults to FactCheckingEvaluator).
        default_top_k: Number of chunks retrieved per evaluation query.
    """

    def __init__(
        self,
        retrieval_service: RetrievalService,
        evaluator: BaseEvaluator | None = None,
        default_top_k: int = 5,
        semantic_judge: GeminiSemanticJudge | None = None,
        evaluation_mode: EvaluationMode | str | None = None,
        routing_policy: str | None = None,
    ) -> None:
        self.retrieval_service = retrieval_service
        self.evaluator = evaluator or FactCheckingEvaluator()
        self.default_top_k = default_top_k
        self.semantic_judge = semantic_judge
        self.evaluation_mode = evaluation_mode
        self.routing_policy = routing_policy or settings.semantic_evaluation_routing_policy
        self._diag_var: ContextVar[
            tuple[ShadowComparisonRecord | None, SemanticEvaluationResult | None] | None
        ] = ContextVar(f"evaluation_diag_{id(self)}", default=None)

    @property
    def last_shadow_record(self) -> ShadowComparisonRecord | None:
        """Context-local shadow diagnostic record from the latest evaluate_turn call."""
        pair = self._diag_var.get()
        return pair[0] if pair is not None else None

    @property
    def last_semantic_result(self) -> SemanticEvaluationResult | None:
        """Context-local semantic evaluation result from the latest evaluate_turn call."""
        pair = self._diag_var.get()
        return pair[1] if pair is not None else None

    def evaluate_turn_with_diagnostics(
        self,
        question: str | GeneratedQuestion,
        candidate_answer: str,
        repo_id: str | None = None,
        repo_url: str | None = None,
        rubric: EvaluationRubric | dict[str, Any] | None = None,
        claims: list[ExtractedClaim] | None = None,
        top_k: int | None = None,
        language: str | None = None,
        context_chunks: Sequence[ContextChunkRef | dict[str, Any]] | None = None,
        target_modules: Sequence[str] | None = None,
        stage: str | None = None,
        investigation_angle: str | None = None,
        pinned_version: dict[str, Any] | None = None,
        interview_id: str | None = None,
        turn_index: int = 0,
        is_follow_up: bool = False,
        investigation_objective: str = "",
        relevant_history: list[dict[str, Any]] | None = None,
    ) -> tuple[
        EnhancedEvaluationResult,
        ShadowComparisonRecord | None,
        SemanticEvaluationResult | None,
    ]:
        """Run evaluation and return request-local (official, shadow_record, semantic_result)."""
        official = self.evaluate_turn(
            question=question,
            candidate_answer=candidate_answer,
            repo_id=repo_id,
            repo_url=repo_url,
            rubric=rubric,
            claims=claims,
            top_k=top_k,
            language=language,
            context_chunks=context_chunks,
            target_modules=target_modules,
            stage=stage,
            investigation_angle=investigation_angle,
            pinned_version=pinned_version,
            interview_id=interview_id,
            turn_index=turn_index,
            is_follow_up=is_follow_up,
            investigation_objective=investigation_objective,
            relevant_history=relevant_history,
        )
        return official, self.last_shadow_record, self.last_semantic_result

    def evaluate_turn(
        self,
        question: str | GeneratedQuestion,
        candidate_answer: str,
        repo_id: str | None = None,
        repo_url: str | None = None,
        rubric: EvaluationRubric | dict[str, Any] | None = None,
        claims: list[ExtractedClaim] | None = None,
        top_k: int | None = None,
        language: str | None = None,
        context_chunks: Sequence[ContextChunkRef | dict[str, Any]] | None = None,
        target_modules: Sequence[str] | None = None,
        stage: str | None = None,
        investigation_angle: str | None = None,
        pinned_version: dict[str, Any] | None = None,
        interview_id: str | None = None,
        turn_index: int = 0,
        is_follow_up: bool = False,
        investigation_objective: str = "",
        relevant_history: list[dict[str, Any]] | None = None,
    ) -> EnhancedEvaluationResult:
        """Execute targeted retrieval and fact-check candidate answer against retrieved evidence.

        Args:
            question: Interview question text or GeneratedQuestion model.
            candidate_answer: Raw response text provided by candidate.
            repo_id: Explicit repository identifier ('owner/repo').
            repo_url: Optional full GitHub URL to resolve canonical repository identifier.
            rubric: Optional scoring rubric or key criteria.
            claims: Optional pre-extracted claims to verify.
            top_k: Optional limit on retrieved context chunks.
            language: Optional programming language filter for retrieval.
            context_chunks: Optional turn context chunks already bound to the question.
            target_modules: Optional planned module file paths for targeted evidence verification.
            stage: Optional investigation stage identifier.
            investigation_angle: Optional investigation angle identifier.

        Returns:
            EnhancedEvaluationResult containing claim verifications, discrepancies,
            citations grounded strictly in retrieved chunks, and 4-dimension scores.

        Raises:
            InvalidRepoIdentifierError: If neither repo_id nor repo_url is provided.
        """
        if not repo_id and not repo_url:
            raise InvalidRepoIdentifierError("Neither 'repo_id' nor 'repo_url' was provided.")

        canonical_repo_id = self.retrieval_service.resolve_repo_id(
            repo_id=repo_id, repo_url=repo_url
        )

        q_text = (
            question.question_text
            if isinstance(question, GeneratedQuestion)
            else str(question or "")
        )
        rubric_stage = stage
        rubric_angle = investigation_angle
        if isinstance(rubric, EvaluationRubric):
            rubric_stage = rubric_stage or rubric.stage
            rubric_angle = rubric_angle or rubric.investigation_angle
        elif isinstance(rubric, dict):
            if not rubric_stage and rubric.get("stage"):
                rubric_stage = str(rubric["stage"])
            if not rubric_angle and rubric.get("investigation_angle"):
                rubric_angle = str(rubric["investigation_angle"])

        # 1. Build targeted semantic search query from question and answer
        search_query = build_retrieval_query(question, candidate_answer)

        # 2. Retrieve repository evidence scoped strictly to canonical_repo_id & pinned version
        candidate_pool: list[Any] = []
        fetch_k = top_k if top_k is not None else max(self.default_top_k, 15)
        max_out = top_k if top_k is not None else max(self.default_top_k, 6)

        pinned_fp = (
            str(pinned_version["index_fingerprint"])
            if isinstance(pinned_version, dict) and pinned_version.get("index_fingerprint")
            else None
        )
        pinned_hash = (
            str(pinned_version["content_hash"])
            if isinstance(pinned_version, dict) and pinned_version.get("content_hash")
            else None
        )
        version_drift_detected = False
        vector_store = getattr(self.retrieval_service, "vector_store", None)
        if (pinned_fp or pinned_hash) and vector_store is not None:
            try:
                summary = vector_store.get_repo_metadata_summary(canonical_repo_id)
                if isinstance(summary, dict):
                    curr_fp = summary.get("index_fingerprint")
                    curr_hashes = summary.get("content_hashes") or []
                    fp_conflict = bool(pinned_fp and curr_fp and str(curr_fp) != pinned_fp)
                    hash_conflict = bool(
                        pinned_hash and curr_hashes and pinned_hash not in curr_hashes
                    )
                    if fp_conflict or hash_conflict:
                        version_drift_detected = True
            except Exception:
                pass

        def _is_version_compatible(res: Any) -> bool:
            if not (pinned_fp or pinned_hash):
                return True
            res_meta = getattr(res, "metadata", None)
            if not isinstance(res_meta, dict):
                return not version_drift_detected
            res_fp = res_meta.get("index_fingerprint")
            res_hash = res_meta.get("repo_content_hash")
            if pinned_fp and res_fp and str(res_fp) != pinned_fp:
                return False
            if pinned_hash and res_hash and str(res_hash) != pinned_hash:
                return False
            if version_drift_detected and not (res_fp or res_hash):
                return False
            return True

        try:
            req = SearchRequest(
                repo_id=canonical_repo_id,
                query=search_query,
                top_k=fetch_k,
                language=language,
            )
            search_response = self.retrieval_service.search(req)
            candidate_pool.extend(
                res for res in search_response.results if _is_version_compatible(res)
            )

            # Supplement with chunks for files explicitly cited in question, answer, or plan
            explicit_paths: list[str] = []
            for path_cand in extract_mentioned_file_paths(f"{q_text}\n{candidate_answer}") + list(
                target_modules or []
            ):
                clean_p = path_cand.replace("\\", "/").lstrip("./")
                if clean_p and clean_p not in explicit_paths:
                    explicit_paths.append(clean_p)
            if explicit_paths and hasattr(self.retrieval_service, "fetch_by_file_paths"):
                targeted = self.retrieval_service.fetch_by_file_paths(
                    canonical_repo_id, explicit_paths[:8]
                )
                if isinstance(targeted, list) and targeted:
                    candidate_pool.extend(
                        res for res in targeted if _is_version_compatible(res)
                    )
        except (RepositoryNotIndexedError, EmptyQueryError) as err:
            logger.warning(
                "Retrieval notice for repo '%s': %s; proceeding with empty context.",
                canonical_repo_id,
                err,
            )
        except Exception as err:
            logger.warning(
                "Unexpected retrieval error for repo '%s': %s; proceeding with empty context.",
                canonical_repo_id,
                err,
            )

        if context_chunks:
            candidate_pool.extend(normalize_context_chunks(context_chunks))

        # 3. Rerank and diversify candidate evidence before normalizing to ContextChunkRef
        selected_raw = select_diverse_evidence(
            candidate_pool,
            query_text=q_text,
            answer_text=candidate_answer,
            stage=rubric_stage,
            investigation_angle=rubric_angle,
            target_modules=target_modules,
            max_results=max_out,
        )
        evidence_chunks = normalize_context_chunks(selected_raw)

        # 4. Evaluate candidate answer deterministically (authoritative scores & verdicts)
        shadow_record: ShadowComparisonRecord | None = None
        semantic_result: SemanticEvaluationResult | None = None
        self._diag_var.set(None)
        if isinstance(self.evaluator, FactCheckingEvaluator):
            emb_provider = self.evaluator.embedding_provider or getattr(
                self.retrieval_service, "embedding_provider", None
            )
            official_result = self.evaluator.evaluate(
                question=question,
                candidate_answer=candidate_answer,
                context_chunks=evidence_chunks,
                rubric=rubric,
                claims=claims,
                embedding_provider=emb_provider,
            )
        else:
            official_result = self.evaluator.evaluate(
                question=question,
                candidate_answer=candidate_answer,
                context_chunks=evidence_chunks,
                rubric=rubric,
                claims=claims,
            )

        # 5. Shadow-mode semantic evaluation (non-interfering diagnostic pass)
        active_mode = resolve_evaluation_mode(self.evaluation_mode)
        if active_mode == EvaluationMode.SHADOW:
            official_result.evaluation_mode = EvaluationMode.SHADOW
            try:
                should_run, route_reason = SemanticReviewRouter.should_evaluate(
                    mode=active_mode,
                    candidate_answer=candidate_answer,
                    deterministic_result=official_result,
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
                        else (
                            route_reason
                            if not should_run
                            else "skipped:no_semantic_judge"
                        )
                    )
                    shadow_record = build_shadow_comparison_record(
                        deterministic_result=official_result,
                        routing_decision="skipped",
                        routing_reason=skip_reason,
                        validation_status="skipped",
                        interview_id=interview_id,
                        turn_index=turn_index,
                        is_follow_up=is_follow_up,
                        repository_version=pinned_version,
                    )
                else:
                    semantic_req = build_semantic_evaluation_request(
                        question=q_text,
                        candidate_answer=candidate_answer,
                        context_chunks=evidence_chunks,
                        deterministic_result=official_result,
                        rubric=rubric,
                        extracted_claims=official_result.claims,
                        investigation_objective=investigation_objective,
                        relevant_history=relevant_history,
                        repository_version=pinned_version,
                        include_deterministic_findings=False,
                    )
                    sem_res, metrics, v_status, fail_reason = self.semantic_judge.assess(
                        semantic_req,
                        context_chunks=evidence_chunks,
                        expected_version=pinned_version,
                    )
                    semantic_result = sem_res
                    shadow_record = build_shadow_comparison_record(
                        deterministic_result=official_result,
                        routing_decision="executed",
                        routing_reason=route_reason,
                        semantic_result=sem_res,
                        metrics=metrics,
                        validation_status=v_status,
                        failure_reason=fail_reason,
                        interview_id=interview_id,
                        turn_index=turn_index,
                        is_follow_up=is_follow_up,
                        repository_version=pinned_version,
                    )
            except Exception as exc:
                logger.warning("Shadow semantic evaluation failed safely: %s", type(exc).__name__)
                shadow_record = build_shadow_comparison_record(
                    deterministic_result=official_result,
                    routing_decision="executed",
                    routing_reason="shadow_error",
                    validation_status="error",
                    failure_reason=type(exc).__name__,
                    interview_id=interview_id,
                    turn_index=turn_index,
                    is_follow_up=is_follow_up,
                    repository_version=pinned_version,
                )

        self._diag_var.set((shadow_record, semantic_result))
        return official_result
