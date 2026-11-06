"""Tests for GrillMe Phase 4 deterministic fact-checking evaluator and mock evaluators."""

from typing import Any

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
    DiscrepancySeverity,
    EnhancedEvaluationResult,
    ExtractedClaim,
)
from backend.app.interview.engine.models import (
    AnswerEvaluationResult,
    ContextChunkRef,
    EvaluationRubric,
    GeneratedQuestion,
)


def _sample_context_chunks() -> list[ContextChunkRef]:
    """Sample repository chunks for testing."""
    return [
        ContextChunkRef(
            file_path="backend/app/interview/checkpointer.py",
            start_line=25,
            end_line=40,
            symbol_name="get_checkpointer",
            content=(
                "def get_checkpointer(db_path: str):\n"
                "    conn = sqlite3.connect(db_path)\n"
                "    conn.execute('PRAGMA journal_mode=WAL;')\n"
                "    return SqliteSaver(conn)"
            ),
            language="python",
            score=0.95,
        ),
        ContextChunkRef(
            file_path="backend/app/rag/vector_store/chroma_store.py",
            start_line=30,
            end_line=50,
            symbol_name="ChromaVectorStore",
            content=(
                "class ChromaVectorStore(VectorStore):\n"
                "    def __init__(self, persist_dir: str):\n"
                "        self.client = chromadb.PersistentClient(path=persist_dir)"
            ),
            language="python",
            score=0.90,
        ),
    ]


class TestNormalizationAndClaimExtraction:
    """Tests for chunk normalization and deterministic claim extraction."""

    def test_normalize_context_chunks_from_refs_and_dicts(self) -> None:
        raw: list[ContextChunkRef | dict[str, Any]] = [
            ContextChunkRef(
                file_path="backend/app/main.py",
                start_line=1,
                end_line=10,
                content="app = FastAPI()",
            ),
            {
                "file_path": "backend/app/core/config.py",
                "start_line": 5,
                "end_line": 20,
                "symbol_name": "Settings",
                "content": "class Settings(BaseSettings): ...",
                "score": 0.85,
            },
        ]
        normalized = normalize_context_chunks(raw)
        assert len(normalized) == 2
        assert isinstance(normalized[0], ContextChunkRef)
        assert isinstance(normalized[1], ContextChunkRef)
        assert normalized[1].symbol_name == "Settings"

    def test_normalize_context_chunks_empty_or_none(self) -> None:
        assert normalize_context_chunks(None) == []
        assert normalize_context_chunks([]) == []

    def test_extract_deterministic_claims(self) -> None:
        answer = (
            "We built the service using FastAPI with modular endpoints. "
            "State persistence uses SQLite in WAL mode. "
            "Errors are handled with custom exceptions and HTTP 404 responses."
        )
        claims = extract_deterministic_claims(answer)
        assert len(claims) >= 2
        assert all(isinstance(c, ExtractedClaim) for c in claims)
        # Check claim IDs
        assert claims[0].claim_id == "c1"
        assert claims[1].claim_id == "c2"

    def test_extract_deterministic_claims_empty(self) -> None:
        assert extract_deterministic_claims("") == []
        assert extract_deterministic_claims("   \n\t") == []


class TestFactCheckingEvaluator:
    """Tests for the deterministic FactCheckingEvaluator."""

    def setup_method(self) -> None:
        self.evaluator = FactCheckingEvaluator()
        self.context = _sample_context_chunks()

    def test_isinstance_base_evaluator(self) -> None:
        assert isinstance(self.evaluator, BaseEvaluator)

    def test_supported_claim_generates_citations_and_no_discrepancy(self) -> None:
        claim = ExtractedClaim(
            claim_id="c1",
            statement="The checkpointer uses SQLite in WAL mode for persistent checkpoints.",
            category=ClaimCategory.IMPLEMENTATION,
        )
        result = self.evaluator.evaluate(
            question="How does state persistence work?",
            candidate_answer="The checkpointer uses SQLite in WAL mode for persistent checkpoints.",
            context_chunks=self.context,
            claims=[claim],
        )

        assert isinstance(result, EnhancedEvaluationResult)
        assert isinstance(result, AnswerEvaluationResult)
        assert len(result.verifications) == 1
        assert result.verifications[0].verdict == ClaimVerdict.SUPPORTED
        assert len(result.verifications[0].citations) >= 1

        citation = result.verifications[0].citations[0]
        assert citation.file_path == "backend/app/interview/checkpointer.py"
        assert citation.start_line == 25
        assert citation.end_line == 40
        assert citation.symbol_name == "get_checkpointer"
        assert len(result.discrepancies) == 0
        assert result.correctness is True

    def test_contradicted_claim_creates_discrepancy_report(self) -> None:
        claim = ExtractedClaim(
            claim_id="c1",
            statement="The system uses an external Redis cluster for storing checkpoints.",
            category=ClaimCategory.DEPENDENCY,
        )
        result = self.evaluator.evaluate(
            question="What storage engine is used for persistence?",
            candidate_answer="The system uses an external Redis cluster for storing checkpoints.",
            context_chunks=self.context,
            claims=[claim],
        )

        assert len(result.verifications) == 1
        assert result.verifications[0].verdict == ClaimVerdict.CONTRADICTED
        assert len(result.discrepancies) == 1

        disc = result.discrepancies[0]
        assert disc.claim_id == "c1"
        assert disc.severity == DiscrepancySeverity.CRITICAL
        assert "Redis" in disc.claimed_assertion
        assert "SQLite" in disc.actual_codebase_behavior
        assert len(disc.evidence_citations) >= 1
        assert disc.evidence_citations[0].file_path == "backend/app/interview/checkpointer.py"

        # Check score impact and follow up
        assert result.dimensions is not None
        assert result.dimensions.technical_accuracy.score <= 2.5
        assert result.should_follow_up is True
        assert result.correctness is False

    def test_insufficient_evidence_does_not_create_discrepancy(self) -> None:
        claim = ExtractedClaim(
            claim_id="c1",
            statement="We integrate with Stripe for payment processing and subscription billing.",
            category=ClaimCategory.DEPENDENCY,
        )
        result = self.evaluator.evaluate(
            question="How is billing handled?",
            candidate_answer="We integrate with Stripe for payment processing.",
            context_chunks=self.context,
            claims=[claim],
        )

        assert len(result.verifications) == 1
        assert result.verifications[0].verdict == ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE
        assert len(result.verifications[0].citations) == 0
        # CRITICAL TEST: Missing evidence MUST NOT produce a discrepancy report
        assert len(result.discrepancies) == 0

    def test_general_knowledge_not_penalized_and_no_discrepancy(self) -> None:
        claim = ExtractedClaim(
            claim_id="c1",
            statement="REST APIs use HTTP 404 status codes to indicate missing resources.",
            category=ClaimCategory.GENERAL_CONCEPT,
        )
        result = self.evaluator.evaluate(
            question="Explain HTTP error handling principles.",
            candidate_answer="REST APIs use HTTP 404 status codes.",
            context_chunks=self.context,
            claims=[claim],
        )

        assert len(result.verifications) == 1
        assert result.verifications[0].verdict == ClaimVerdict.GENERAL_KNOWLEDGE
        assert len(result.verifications[0].citations) == 0
        assert len(result.discrepancies) == 0
        assert result.dimensions is not None
        assert result.dimensions.technical_accuracy.score >= 4.0

    def test_no_fabricated_citations(self) -> None:
        result = self.evaluator.evaluate(
            question="Describe your storage and vector indexing.",
            candidate_answer=(
                "We use ChromaVectorStore for vectors and SQLite for checkpointing."
            ),
            context_chunks=self.context,
        )

        valid_paths = {c.file_path for c in self.context}
        for v in result.verifications:
            for cit in v.citations:
                assert cit.file_path in valid_paths

        for disc in result.discrepancies:
            for cit in disc.evidence_citations:
                assert cit.file_path in valid_paths

    def test_empty_candidate_answer(self) -> None:
        result = self.evaluator.evaluate(
            question="Explain the architecture.",
            candidate_answer="",
            context_chunks=self.context,
        )
        assert result.overall_score == 2.0  # 1.0 * 2.0
        assert result.correctness is False
        assert result.should_follow_up is True
        assert len(result.claims) == 0

    def test_empty_context_chunks_does_not_crash(self) -> None:
        result = self.evaluator.evaluate(
            question="Explain the architecture.",
            candidate_answer="We use SQLite in WAL mode.",
            context_chunks=[],
        )
        assert isinstance(result, EnhancedEvaluationResult)
        assert len(result.discrepancies) == 0
        assert all(
            v.verdict
            in (
                ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE,
                ClaimVerdict.GENERAL_KNOWLEDGE,
            )
            for v in result.verifications
        )

    def test_accepts_generated_question_and_rubric(self) -> None:
        q = GeneratedQuestion(
            question_text="Explain SQLite checkpointer configuration.",
            topic="Persistence",
            rubric=EvaluationRubric(
                criteria=["Understand WAL mode"],
                key_points=["PRAGMA journal_mode=WAL"],
            ),
        )
        result = self.evaluator.evaluate(
            question=q,
            candidate_answer="The checkpointer executes PRAGMA journal_mode=WAL on SQLite connect.",
            context_chunks=self.context,
        )
        assert result.overall_score > 6.0
        assert len(result.verifications) >= 1

    def test_grounded_in_evidence_false_when_all_claims_unverified_even_with_chunks(self) -> None:
        claim = ExtractedClaim(
            claim_id="c1",
            statement="We integrate with Stripe for payment processing.",
            category=ClaimCategory.DEPENDENCY,
        )
        result = self.evaluator.evaluate(
            question="How is billing handled?",
            candidate_answer="We integrate with Stripe for payment processing.",
            context_chunks=self.context,
            claims=[claim],
        )
        assert len(result.verifications) == 1
        assert result.verifications[0].verdict == ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE
        # Grounding must be False because no claim was corroborated
        assert result.grounded_in_evidence is False
        assert result.confidence_score == 0.7

    def test_grounded_in_evidence_true_when_supported_and_no_discrepancy(self) -> None:
        claim = ExtractedClaim(
            claim_id="c1",
            statement="The checkpointer uses SQLite in WAL mode for persistent checkpoints.",
            category=ClaimCategory.IMPLEMENTATION,
        )
        result = self.evaluator.evaluate(
            question="How does state persistence work?",
            candidate_answer="The checkpointer uses SQLite in WAL mode for persistent checkpoints.",
            context_chunks=self.context,
            claims=[claim],
        )
        assert len(result.discrepancies) == 0
        assert any(v.verdict == ClaimVerdict.SUPPORTED for v in result.verifications)
        assert result.grounded_in_evidence is True
        assert result.confidence_score == 1.0

    def test_grounded_in_evidence_false_when_contradicted(self) -> None:
        claim = ExtractedClaim(
            claim_id="c1",
            statement="The system uses an external Redis cluster for storing checkpoints.",
            category=ClaimCategory.DEPENDENCY,
        )
        result = self.evaluator.evaluate(
            question="What storage engine is used for persistence?",
            candidate_answer="The system uses an external Redis cluster for storing checkpoints.",
            context_chunks=self.context,
            claims=[claim],
        )
        assert len(result.discrepancies) >= 1
        assert result.grounded_in_evidence is False
        assert result.confidence_score == 1.0

    def test_grounded_in_evidence_false_when_empty_retrieval(self) -> None:
        result = self.evaluator.evaluate(
            question="Explain the persistence layer.",
            candidate_answer="The checkpointer uses SQLite in WAL mode for persistence.",
            context_chunks=[],
        )
        assert result.grounded_in_evidence is False
        assert result.confidence_score == 0.5


class TestMockEvaluatorScenarios:
    """Tests for MockEvaluator test simulation scenarios."""

    def setup_method(self) -> None:
        self.context = _sample_context_chunks()

    def test_scenario_accurate(self) -> None:
        mock = MockEvaluator(scenario="accurate")
        result = mock.evaluate(
            question="Explain persistence.",
            candidate_answer="We use SQLite with WAL mode.",
            context_chunks=self.context,
        )
        assert result.overall_score >= 8.0
        assert result.correctness is True
        assert result.should_follow_up is False
        assert len(result.discrepancies) == 0
        assert result.verifications[0].verdict == ClaimVerdict.SUPPORTED

    def test_scenario_contradicted(self) -> None:
        mock = MockEvaluator(scenario="contradicted")
        result = mock.evaluate(
            question="Explain persistence.",
            candidate_answer="We use Redis for all caching.",
            context_chunks=self.context,
        )
        assert result.overall_score <= 4.0
        assert result.correctness is False
        assert result.should_follow_up is True
        assert len(result.discrepancies) == 1
        assert result.discrepancies[0].severity == DiscrepancySeverity.CRITICAL
        assert result.verifications[0].verdict == ClaimVerdict.CONTRADICTED

    def test_scenario_insufficient_evidence(self) -> None:
        mock = MockEvaluator(scenario="insufficient_evidence")
        result = mock.evaluate(
            question="Explain billing.",
            candidate_answer="We use Stripe webhooks.",
            context_chunks=self.context,
        )
        assert len(result.discrepancies) == 0
        assert result.verifications[0].verdict == ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE

    def test_scenario_general_knowledge(self) -> None:
        mock = MockEvaluator(scenario="general_knowledge")
        result = mock.evaluate(
            question="Explain HTTP 404.",
            candidate_answer="HTTP 404 means not found.",
            context_chunks=self.context,
        )
        assert len(result.discrepancies) == 0
        assert result.verifications[0].verdict == ClaimVerdict.GENERAL_KNOWLEDGE
        assert result.dimensions is not None
        assert result.dimensions.technical_accuracy.score >= 4.0

    def test_scenario_partially_correct(self) -> None:
        mock = MockEvaluator(scenario="partially_correct")
        result = mock.evaluate(
            question="Explain stack.",
            candidate_answer="FastAPI for routing and Redis for db.",
            context_chunks=self.context,
        )
        assert len(result.verifications) == 2
        verdicts = {v.verdict for v in result.verifications}
        assert ClaimVerdict.SUPPORTED in verdicts
        assert ClaimVerdict.CONTRADICTED in verdicts
        assert len(result.discrepancies) == 1
        assert result.should_follow_up is True

    def test_scenario_auto_delegates_to_fact_checking_evaluator(self) -> None:
        mock = MockEvaluator(scenario="auto")
        result = mock.evaluate(
            question="Explain checkpointer.",
            candidate_answer="The checkpointer uses SQLite in WAL mode.",
            context_chunks=self.context,
        )
        assert result.verifications[0].verdict == ClaimVerdict.SUPPORTED

    def test_score_boundaries_and_serialization(self) -> None:
        mock = MockEvaluator(scenario="accurate")
        result = mock.evaluate(
            question="Question text",
            candidate_answer="Candidate answer",
            context_chunks=self.context,
        )
        # Dimensions strictly 1.0 - 5.0
        assert result.dimensions is not None
        for dim in (
            result.dimensions.technical_accuracy,
            result.dimensions.implementation_depth,
            result.dimensions.architectural_clarity,
            result.dimensions.edge_case_awareness,
        ):
            assert 1.0 <= dim.score <= 5.0

        # Overall score strictly 0.0 - 10.0
        assert 0.0 <= result.overall_score <= 10.0

        # Serialization roundtrip
        dumped = result.model_dump()
        reconstructed = EnhancedEvaluationResult.model_validate(dumped)
        assert reconstructed.overall_score == result.overall_score
        assert reconstructed.feedback == result.feedback
