"""Targeted RAG search and fact-checking evaluation pipeline for GrillMe."""

import logging
from typing import Any

from backend.app.evaluation.evaluator import (
    BaseEvaluator,
    FactCheckingEvaluator,
    normalize_context_chunks,
)
from backend.app.evaluation.models import (
    EnhancedEvaluationResult,
    ExtractedClaim,
)
from backend.app.interview.engine.models import (
    ContextChunkRef,
    EvaluationRubric,
    GeneratedQuestion,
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
    ) -> None:
        self.retrieval_service = retrieval_service
        self.evaluator = evaluator or FactCheckingEvaluator()
        self.default_top_k = default_top_k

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

        # 1. Build targeted semantic search query from question and answer
        search_query = build_retrieval_query(question, candidate_answer)

        # 2. Retrieve repository evidence scoped strictly to canonical_repo_id
        evidence_chunks: list[ContextChunkRef] = []
        try:
            req = SearchRequest(
                repo_id=canonical_repo_id,
                query=search_query,
                top_k=top_k or self.default_top_k,
                language=language,
            )
            search_response = self.retrieval_service.search(req)
            # 3. Normalize returned QueryResult items to ContextChunkRef models
            evidence_chunks = normalize_context_chunks(search_response.results)
        except (RepositoryNotIndexedError, EmptyQueryError) as err:
            logger.warning(
                "Retrieval notice for repo '%s': %s; proceeding with empty context.",
                canonical_repo_id,
                err,
            )
            evidence_chunks = []
        except Exception as err:
            logger.warning(
                "Unexpected retrieval error for repo '%s': %s; proceeding with empty context.",
                canonical_repo_id,
                err,
            )
            evidence_chunks = []

        # 4. Evaluate candidate answer against retrieved evidence
        return self.evaluator.evaluate(
            question=question,
            candidate_answer=candidate_answer,
            context_chunks=evidence_chunks,
            rubric=rubric,
            claims=claims,
        )
