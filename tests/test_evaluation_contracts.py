"""Tests for GrillMe Phase 4 evaluation data models and contracts."""

import pytest
from pydantic import ValidationError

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
from backend.app.interview.engine.models import (
    AnswerEvaluationResult,
    ContextChunkRef,
)


def _sample_dimensions(
    tech: float = 4.0, depth: float = 3.5, arch: float = 4.5, edge: float = 3.0
) -> EvaluationDimensions:
    return EvaluationDimensions(
        technical_accuracy=DimensionScore(
            score=tech,
            rationale="Accurately described SQLite WAL mode configuration.",
            strengths=["Cited specific PRAGMA statements"],
            gaps=[],
        ),
        implementation_depth=DimensionScore(
            score=depth,
            rationale="Good explanation of connection pooling mechanics.",
            strengths=["Detailed connection lifecycle"],
            gaps=["Did not explain failure recovery under locked db"],
        ),
        architectural_clarity=DimensionScore(
            score=arch,
            rationale="Clear decoupling between checkpointer and graph nodes.",
            strengths=["Articulated interface boundaries"],
            gaps=[],
        ),
        edge_case_awareness=DimensionScore(
            score=edge,
            rationale="Addressed concurrency basics but omitted timeout handling.",
            strengths=["Mentioned thread safety"],
            gaps=["Did not detail timeout or deadlock recovery"],
        ),
    )


class TestExtractedClaim:
    """Tests for ExtractedClaim model."""

    def test_valid_extracted_claim(self) -> None:
        claim = ExtractedClaim(
            claim_id="c1",
            statement="The application uses FastAPI for HTTP routing.",
            category=ClaimCategory.DEPENDENCY,
            quote="we built our endpoints with FastAPI",
        )
        assert claim.claim_id == "c1"
        assert claim.statement == "The application uses FastAPI for HTTP routing."
        assert claim.category == ClaimCategory.DEPENDENCY
        assert claim.quote == "we built our endpoints with FastAPI"

    def test_default_category(self) -> None:
        claim = ExtractedClaim(claim_id="c2", statement="Functions use type hints.")
        assert claim.category == ClaimCategory.IMPLEMENTATION
        assert claim.quote is None

    def test_invalid_category_raises(self) -> None:
        with pytest.raises(ValidationError):
            ExtractedClaim(claim_id="c3", statement="Bad category", category="unknown_category")  # type: ignore[arg-type]

    def test_empty_statement_raises(self) -> None:
        with pytest.raises(ValidationError):
            ExtractedClaim(claim_id="c4", statement="")


class TestEvidenceCitation:
    """Tests for EvidenceCitation model."""

    def test_valid_citation(self) -> None:
        citation = EvidenceCitation(
            file_path="backend/app/main.py",
            start_line=10,
            end_line=25,
            symbol_name="create_app",
            snippet="app = FastAPI()",
        )
        assert citation.file_path == "backend/app/main.py"
        assert citation.start_line == 10
        assert citation.end_line == 25
        assert citation.symbol_name == "create_app"

    def test_invalid_line_range_raises(self) -> None:
        with pytest.raises(ValidationError, match="end_line .* cannot be less than start_line"):
            EvidenceCitation(
                file_path="backend/app/main.py",
                start_line=50,
                end_line=20,
            )

    def test_negative_start_line_raises(self) -> None:
        with pytest.raises(ValidationError):
            EvidenceCitation(
                file_path="backend/app/main.py",
                start_line=0,
            )

    def test_from_context_chunk_factory(self) -> None:
        chunk = ContextChunkRef(
            file_path="backend/app/rag/vector_store/chroma_store.py",
            start_line=45,
            end_line=60,
            symbol_name="add_chunks",
            content="def add_chunks(self, chunks: list[CodeChunk]) -> list[str]:\n    ...",
            language="python",
            score=0.92,
        )
        citation = EvidenceCitation.from_context_chunk(chunk)
        assert citation.file_path == "backend/app/rag/vector_store/chroma_store.py"
        assert citation.start_line == 45
        assert citation.end_line == 60
        assert citation.symbol_name == "add_chunks"
        assert citation.snippet is not None
        assert "def add_chunks" in citation.snippet

    def test_from_dict_factory(self) -> None:
        data = {
            "file_path": "backend/app/interview/state.py",
            "start_line": 64,
            "end_line": 90,
            "symbol_name": "InterviewState",
            "content": "class InterviewState(TypedDict): ...",
        }
        citation = EvidenceCitation.from_dict(data)
        assert citation.file_path == "backend/app/interview/state.py"
        assert citation.start_line == 64
        assert citation.symbol_name == "InterviewState"


class TestClaimVerification:
    """Tests for ClaimVerification model."""

    def test_supported_claim_verification(self) -> None:
        verification = ClaimVerification(
            claim_id="c1",
            verdict=ClaimVerdict.SUPPORTED,
            reasoning="Evidence chunk verifies SQLite checkpointer WAL PRAGMA.",
            citations=[
                EvidenceCitation(
                    file_path="backend/app/interview/checkpointer.py",
                    start_line=30,
                    end_line=35,
                    snippet="conn.execute('PRAGMA journal_mode=WAL;')",
                )
            ],
        )
        assert verification.verdict == ClaimVerdict.SUPPORTED
        assert len(verification.citations) == 1
        assert verification.contradiction_detail is None

    def test_contradicted_claim_populates_contradiction_detail(self) -> None:
        verification = ClaimVerification(
            claim_id="c2",
            verdict=ClaimVerdict.CONTRADICTED,
            reasoning="Candidate claimed async def endpoints, but sync def is used.",
            citations=[],
        )
        assert verification.verdict == ClaimVerdict.CONTRADICTED
        assert verification.contradiction_detail == verification.reasoning

    def test_invalid_verdict_raises(self) -> None:
        with pytest.raises(ValidationError):
            ClaimVerification(
                claim_id="c3",
                verdict="maybe_true",  # type: ignore[arg-type]
                reasoning="Not a valid enum verdict",
            )


class TestDiscrepancyReport:
    """Tests for DiscrepancyReport model."""

    def test_valid_discrepancy_report(self) -> None:
        report = DiscrepancyReport(
            discrepancy_id="disc_1",
            claim_id="c2",
            claimed_assertion="The vector store uses Milvus cluster.",
            actual_codebase_behavior="The vector store uses local embedded ChromaDB.",
            severity=DiscrepancySeverity.CRITICAL,
            evidence_citations=[
                EvidenceCitation(
                    file_path="backend/app/rag/vector_store/chroma_store.py",
                    start_line=1,
                    end_line=20,
                    snippet="class ChromaVectorStore(VectorStore):",
                )
            ],
            explanation=(
                "The candidate claimed an external Milvus cluster, "
                "which is entirely absent from the repo."
            ),
        )
        assert report.discrepancy_id == "disc_1"
        assert report.severity == DiscrepancySeverity.CRITICAL
        assert len(report.evidence_citations) == 1


class TestDimensionScoreAndDimensions:
    """Tests for DimensionScore and EvaluationDimensions models."""

    def test_valid_dimension_score(self) -> None:
        dim = DimensionScore(
            score=4.5,
            rationale="Excellent clarity and accuracy.",
            strengths=["Deep code knowledge"],
            gaps=["Minor edge case missed"],
        )
        assert dim.score == 4.5
        assert dim.rationale == "Excellent clarity and accuracy."

    @pytest.mark.parametrize("invalid_score", [0.9, 0.0, -1.0, 5.1, 10.0])
    def test_dimension_score_out_of_bounds(self, invalid_score: float) -> None:
        with pytest.raises(ValidationError):
            DimensionScore(
                score=invalid_score,
                rationale="Out of bounds score test",
            )

    def test_evaluation_dimensions_aggregations(self) -> None:
        dims = _sample_dimensions(tech=4.0, depth=3.0, arch=5.0, edge=2.0)
        # Average: (4.0 + 3.0 + 5.0 + 2.0) / 4 = 14.0 / 4 = 3.5
        assert dims.average_score() == 3.5
        # 10-scale: 3.5 * 2.0 = 7.0
        assert dims.to_ten_scale() == 7.0


class TestEnhancedEvaluationResult:
    """Tests for EnhancedEvaluationResult model and backward compatibility."""

    def test_isinstance_of_answer_evaluation_result(self) -> None:
        result = EnhancedEvaluationResult(
            technical_accuracy=8.0,
            codebase_grounding=7.5,
            reasoning_and_depth=8.0,
            overall_score=7.8,
            feedback="Good technical response.",
            correctness=True,
            strengths=["Good architecture understanding"],
            weaknesses=["Needs more error handling detail"],
        )
        assert isinstance(result, AnswerEvaluationResult)
        assert result.overall_score == 7.8
        assert result.technical_accuracy == 8.0
        assert result.feedback == "Good technical response."
        assert result.should_follow_up is False

    def test_derives_legacy_fields_from_dimensions(self) -> None:
        dims = _sample_dimensions(tech=4.5, depth=4.0, arch=4.5, edge=3.0)
        # Average: (4.5 + 4.0 + 4.5 + 3.0) / 4 = 16.0 / 4 = 4.0
        # Derived:
        # tech = 4.5 * 2.0 = 9.0
        # depth = 4.0 * 2.0 = 8.0
        # overall = 4.0 * 2.0 = 8.0
        result = EnhancedEvaluationResult(
            feedback="Derived from dimensions successfully.",
            dimensions=dims,
            claims=[
                ExtractedClaim(claim_id="c1", statement="Uses SQLite checkpointer"),
            ],
            verifications=[
                ClaimVerification(
                    claim_id="c1",
                    verdict=ClaimVerdict.SUPPORTED,
                    reasoning="Verified against checkpointer.py",
                )
            ],
        )
        assert result.technical_accuracy == 9.0
        assert result.reasoning_and_depth == 8.0
        assert result.overall_score == 8.0
        assert result.codebase_grounding == 10.0  # 1/1 supported claim
        assert len(result.claims) == 1
        assert len(result.verifications) == 1

    def test_preserves_explicit_legacy_fields_when_provided(self) -> None:
        dims = _sample_dimensions(tech=5.0, depth=5.0, arch=5.0, edge=5.0)
        result = EnhancedEvaluationResult(
            overall_score=6.5,  # Explicitly set differently
            technical_accuracy=7.0,
            codebase_grounding=6.0,
            reasoning_and_depth=6.5,
            feedback="Explicit scores override dimension defaults.",
            dimensions=dims,
        )
        assert result.overall_score == 6.5
        assert result.technical_accuracy == 7.0
        assert result.codebase_grounding == 6.0
        assert result.reasoning_and_depth == 6.5

    @pytest.mark.parametrize("invalid_score", [-0.1, 10.1, 15.0])
    def test_overall_score_boundary_validation(self, invalid_score: float) -> None:
        with pytest.raises(ValidationError):
            EnhancedEvaluationResult(
                overall_score=invalid_score,
                technical_accuracy=5.0,
                codebase_grounding=5.0,
                reasoning_and_depth=5.0,
                feedback="Boundary test",
            )

    @pytest.mark.parametrize("invalid_conf", [-0.1, 1.1, 2.0])
    def test_confidence_score_boundary_validation(self, invalid_conf: float) -> None:
        with pytest.raises(ValidationError):
            EnhancedEvaluationResult(
                overall_score=8.0,
                technical_accuracy=8.0,
                codebase_grounding=8.0,
                reasoning_and_depth=8.0,
                feedback="Confidence test",
                confidence_score=invalid_conf,
            )

    def test_serialization_roundtrip(self) -> None:
        dims = _sample_dimensions(tech=4.0, depth=4.0, arch=4.0, edge=4.0)
        orig = EnhancedEvaluationResult(
            feedback="Testing serialization.",
            dimensions=dims,
            claims=[ExtractedClaim(claim_id="c1", statement="Test statement")],
            verifications=[
                ClaimVerification(
                    claim_id="c1",
                    verdict=ClaimVerdict.SUPPORTED,
                    reasoning="Verified",
                )
            ],
            discrepancies=[],
            should_follow_up=False,
        )
        dumped = orig.model_dump()
        reconstructed = EnhancedEvaluationResult.model_validate(dumped)
        assert reconstructed.overall_score == orig.overall_score
        assert reconstructed.feedback == orig.feedback
        assert len(reconstructed.claims) == 1
        assert reconstructed.claims[0].claim_id == "c1"
        assert reconstructed.verifications[0].verdict == ClaimVerdict.SUPPORTED
