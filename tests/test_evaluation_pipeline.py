"""Tests for GrillMe Phase 4 targeted RAG search and evaluation pipeline."""

from unittest.mock import MagicMock

import pytest

from backend.app.evaluation.evaluator import (
    BaseEvaluator,
    FactCheckingEvaluator,
    MockEvaluator,
)
from backend.app.evaluation.models import (
    ClaimCategory,
    ClaimVerdict,
    DiscrepancySeverity,
    EnhancedEvaluationResult,
    ExtractedClaim,
)
from backend.app.evaluation.pipeline import (
    EvaluationPipeline,
    build_retrieval_query,
)
from backend.app.interview.engine.models import GeneratedQuestion
from backend.app.rag.exceptions import InvalidRepoIdentifierError, RepositoryNotIndexedError
from backend.app.rag.models import QueryResult, SearchRequest, SearchResponse
from backend.app.rag.services.retrieval_service import RetrievalService


def _create_sample_query_result(
    file_path: str = "backend/app/interview/checkpointer.py",
    symbol_name: str | None = "get_checkpointer",
    start_line: int | None = 25,
    end_line: int | None = 45,
    content: str = (
        "def get_checkpointer(db_path: str):\n"
        "    conn = sqlite3.connect(db_path)\n"
        "    conn.execute('PRAGMA journal_mode=WAL;')\n"
        "    return SqliteSaver(conn)"
    ),
) -> QueryResult:
    """Helper to construct a QueryResult model matching the RAG search interface."""
    return QueryResult(
        chunk_id=f"test_owner/test_repo:{file_path}:function:{symbol_name}:{start_line}:abc123",
        repo_id="test_owner/test_repo",
        file_path=file_path,
        language="python",
        chunk_type="function",
        symbol_name=symbol_name,
        start_line=start_line,
        end_line=end_line,
        content=content,
        distance=0.08,
        score=0.92,
        metadata={},
    )


class TestBuildRetrievalQuery:
    """Tests for retrieval query construction."""

    def test_query_includes_both_question_and_answer(self) -> None:
        q = "How does persistence work?"
        a = "We use SQLite in WAL mode."
        query = build_retrieval_query(q, a)
        assert q in query
        assert a in query
        assert query == "How does persistence work? We use SQLite in WAL mode."

    def test_query_with_generated_question_model(self) -> None:
        gq = GeneratedQuestion(
            question_text="Explain repository scoping in vector search.",
            topic="Search",
        )
        a = "Search queries filter by repo_id in metadata."
        query = build_retrieval_query(gq, a)
        assert "Explain repository scoping in vector search." in query
        assert a in query

    def test_query_truncation_preserves_token_boundaries(self) -> None:
        long_answer = "word " * 150
        query = build_retrieval_query("Question", long_answer, max_length=100)
        assert len(query) <= 100
        assert not query.endswith(" ")


class TestEvaluationPipeline:
    """Tests for EvaluationPipeline integration."""

    def setup_method(self) -> None:
        self.mock_retrieval = MagicMock(spec=RetrievalService)
        # Default resolve_repo_id behavior
        self.mock_retrieval.resolve_repo_id.side_effect = (
            lambda repo_id=None, repo_url=None: repo_id
            or (repo_url.replace("https://github.com/", "") if repo_url else "unknown/repo")
        )

    def test_relevant_chunks_retrieved_and_passed_to_evaluator(self) -> None:
        qr = _create_sample_query_result()
        self.mock_retrieval.search.return_value = SearchResponse(
            repo_id="test_owner/test_repo",
            query="test query",
            total_results=1,
            results=[qr],
        )

        pipeline = EvaluationPipeline(
            retrieval_service=self.mock_retrieval,
            evaluator=FactCheckingEvaluator(),
        )

        result = pipeline.evaluate_turn(
            question="How does persistence work?",
            candidate_answer="The checkpointer uses SQLite in WAL mode.",
            repo_id="test_owner/test_repo",
        )

        assert isinstance(result, EnhancedEvaluationResult)
        assert self.mock_retrieval.search.called
        search_req: SearchRequest = self.mock_retrieval.search.call_args[0][0]
        assert search_req.repo_id == "test_owner/test_repo"

        # Check evidence citation in evaluation
        assert len(result.verifications) >= 1
        assert result.verifications[0].verdict == ClaimVerdict.SUPPORTED
        assert len(result.verifications[0].citations) >= 1
        assert (
            result.verifications[0].citations[0].file_path
            == "backend/app/interview/checkpointer.py"
        )

    def test_query_includes_interview_question_and_candidate_answer(self) -> None:
        self.mock_retrieval.search.return_value = SearchResponse(
            repo_id="org/repo",
            query="",
            total_results=0,
            results=[],
        )
        pipeline = EvaluationPipeline(retrieval_service=self.mock_retrieval)

        question = "What database is used for storing checkpoints?"
        answer = "The system uses SQLite with write-ahead logging."
        pipeline.evaluate_turn(
            question=question,
            candidate_answer=answer,
            repo_id="org/repo",
        )

        search_req: SearchRequest = self.mock_retrieval.search.call_args[0][0]
        assert question in search_req.query
        assert answer in search_req.query

    def test_repository_tenant_scope_preserved_exactly(self) -> None:
        self.mock_retrieval.search.return_value = SearchResponse(
            repo_id="scoped-org/isolated-repo",
            query="",
            total_results=0,
            results=[],
        )
        pipeline = EvaluationPipeline(retrieval_service=self.mock_retrieval)

        pipeline.evaluate_turn(
            question="Explain boundaries",
            candidate_answer="Answer",
            repo_id="scoped-org/isolated-repo",
        )

        search_req: SearchRequest = self.mock_retrieval.search.call_args[0][0]
        assert search_req.repo_id == "scoped-org/isolated-repo"

    def test_repository_url_resolution(self) -> None:
        self.mock_retrieval.search.return_value = SearchResponse(
            repo_id="org/repo",
            query="",
            total_results=0,
            results=[],
        )
        pipeline = EvaluationPipeline(retrieval_service=self.mock_retrieval)

        pipeline.evaluate_turn(
            question="Question",
            candidate_answer="Answer",
            repo_url="https://github.com/org/repo",
        )

        assert self.mock_retrieval.resolve_repo_id.called
        assert self.mock_retrieval.search.called

    def test_missing_repo_identifier_raises_error(self) -> None:
        pipeline = EvaluationPipeline(retrieval_service=self.mock_retrieval)
        with pytest.raises(InvalidRepoIdentifierError):
            pipeline.evaluate_turn(
                question="Question",
                candidate_answer="Answer",
                repo_id=None,
                repo_url=None,
            )

    def test_evidence_file_paths_and_line_ranges_survive_normalization(self) -> None:
        qr = _create_sample_query_result(
            file_path="backend/app/rag/vector_store/chroma_store.py",
            symbol_name="ChromaVectorStore",
            start_line=30,
            end_line=60,
            content=(
                "class ChromaVectorStore(VectorStore):\n"
                "    def __init__(self, persist_dir: str):\n"
                "        self.client = chromadb.PersistentClient(path=persist_dir)"
            ),
        )
        self.mock_retrieval.search.return_value = SearchResponse(
            repo_id="owner/repo",
            query="",
            total_results=1,
            results=[qr],
        )

        pipeline = EvaluationPipeline(
            retrieval_service=self.mock_retrieval,
            evaluator=FactCheckingEvaluator(),
        )

        claim = ExtractedClaim(
            claim_id="c1",
            statement="ChromaVectorStore initializes a PersistentClient from chromadb.",
            category=ClaimCategory.IMPLEMENTATION,
        )

        result = pipeline.evaluate_turn(
            question="How is vector storage implemented?",
            candidate_answer="ChromaVectorStore initializes a PersistentClient from chromadb.",
            repo_id="owner/repo",
            claims=[claim],
        )

        assert len(result.verifications) == 1
        citation = result.verifications[0].citations[0]
        assert citation.file_path == "backend/app/rag/vector_store/chroma_store.py"
        assert citation.start_line == 30
        assert citation.end_line == 60
        assert citation.symbol_name == "ChromaVectorStore"

    def test_empty_retrieval_produces_safe_result_with_no_fabricated_citations(self) -> None:
        self.mock_retrieval.search.return_value = SearchResponse(
            repo_id="owner/repo",
            query="",
            total_results=0,
            results=[],
        )
        pipeline = EvaluationPipeline(retrieval_service=self.mock_retrieval)

        result = pipeline.evaluate_turn(
            question="Explain module architecture",
            candidate_answer="The module uses custom service classes.",
            repo_id="owner/repo",
        )

        assert isinstance(result, EnhancedEvaluationResult)
        assert len(result.discrepancies) == 0
        for v in result.verifications:
            assert len(v.citations) == 0

    def test_unsupported_claims_remain_unverified_rather_than_contradicted(self) -> None:
        # Chunks returned only discuss checkpointer, not billing
        qr = _create_sample_query_result()
        self.mock_retrieval.search.return_value = SearchResponse(
            repo_id="owner/repo",
            query="",
            total_results=1,
            results=[qr],
        )
        pipeline = EvaluationPipeline(retrieval_service=self.mock_retrieval)

        claim = ExtractedClaim(
            claim_id="c1",
            statement="We integrate with Stripe webhooks for customer subscription billing.",
            category=ClaimCategory.DEPENDENCY,
        )

        result = pipeline.evaluate_turn(
            question="How is billing handled?",
            candidate_answer="We integrate with Stripe webhooks for billing.",
            repo_id="owner/repo",
            claims=[claim],
        )

        assert len(result.verifications) == 1
        assert result.verifications[0].verdict == ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE
        # CRITICAL TEST: Unsupported MUST NOT produce a discrepancy report
        assert len(result.discrepancies) == 0

    def test_contradicted_claims_preserve_correct_discrepancy_citations(self) -> None:
        qr = _create_sample_query_result(
            file_path="backend/app/interview/checkpointer.py",
            start_line=25,
            end_line=45,
            content="def get_checkpointer(db_path: str):\n    conn = sqlite3.connect(db_path)",
        )
        self.mock_retrieval.search.return_value = SearchResponse(
            repo_id="owner/repo",
            query="",
            total_results=1,
            results=[qr],
        )
        pipeline = EvaluationPipeline(retrieval_service=self.mock_retrieval)

        claim = ExtractedClaim(
            claim_id="c1",
            statement="The application uses an external Redis cluster for state persistence.",
            category=ClaimCategory.DEPENDENCY,
        )

        result = pipeline.evaluate_turn(
            question="What is the persistence layer?",
            candidate_answer=(
                "The application uses an external Redis cluster for state persistence."
            ),
            repo_id="owner/repo",
            claims=[claim],
        )

        assert len(result.discrepancies) == 1
        disc = result.discrepancies[0]
        assert disc.severity == DiscrepancySeverity.CRITICAL
        assert len(disc.evidence_citations) == 1
        assert disc.evidence_citations[0].file_path == "backend/app/interview/checkpointer.py"
        assert disc.evidence_citations[0].start_line == 25
        assert disc.evidence_citations[0].end_line == 45

    def test_pipeline_uses_injected_dependencies(self) -> None:
        mock_evaluator = MagicMock(spec=BaseEvaluator)
        mock_evaluator.evaluate.return_value = EnhancedEvaluationResult(
            feedback="Injected evaluator response",
            overall_score=9.0,
            technical_accuracy=9.0,
            codebase_grounding=9.0,
            reasoning_and_depth=9.0,
            correctness=True,
        )

        self.mock_retrieval.search.return_value = SearchResponse(
            repo_id="owner/repo",
            query="",
            total_results=0,
            results=[],
        )

        pipeline = EvaluationPipeline(
            retrieval_service=self.mock_retrieval,
            evaluator=mock_evaluator,
        )

        result = pipeline.evaluate_turn(
            question="Question",
            candidate_answer="Answer",
            repo_id="owner/repo",
        )

        assert self.mock_retrieval.search.called
        assert mock_evaluator.evaluate.called
        assert result.feedback == "Injected evaluator response"

    def test_repository_not_indexed_handled_gracefully(self) -> None:
        self.mock_retrieval.search.side_effect = RepositoryNotIndexedError("unindexed/repo")
        pipeline = EvaluationPipeline(
            retrieval_service=self.mock_retrieval,
            evaluator=MockEvaluator(scenario="general_knowledge"),
        )

        result = pipeline.evaluate_turn(
            question="Explain HTTP status codes",
            candidate_answer="HTTP 404 means not found.",
            repo_id="unindexed/repo",
        )

        assert isinstance(result, EnhancedEvaluationResult)
        assert len(result.discrepancies) == 0
