"""Unit tests for Phase 5 reporting contracts, schemas, and backward compatibility adapters."""

import pytest
from pydantic import ValidationError

from backend.app.evaluation.models import (
    ClaimVerdict,
    DiscrepancySeverity,
    EvidenceCitation,
)
from backend.app.interview.engine.models import FinalReportResult
from backend.app.reporting.models import (
    ComprehensiveReport,
    DimensionSummary,
    DiscrepancyExplanation,
    EvidenceHighlight,
    PerformanceBand,
    RetryPracticeQuestion,
    TopicPerformance,
    TurnScorecard,
)


def _sample_citation() -> EvidenceCitation:
    """Helper to construct a valid EvidenceCitation for testing."""
    return EvidenceCitation(
        file_path="backend/app/interview/checkpointer.py",
        start_line=25,
        end_line=45,
        symbol_name="get_checkpointer",
        snippet="conn.execute('PRAGMA journal_mode=WAL;')",
    )


class TestPerformanceBand:
    """Tests for PerformanceBand classification and threshold mapping."""

    @pytest.mark.parametrize(
        ("score", "expected_band"),
        [
            (10.0, PerformanceBand.EXCEPTIONAL),
            (8.5, PerformanceBand.EXCEPTIONAL),
            (8.4, PerformanceBand.PROFICIENT),
            (7.0, PerformanceBand.PROFICIENT),
            (6.9, PerformanceBand.DEVELOPING),
            (5.0, PerformanceBand.DEVELOPING),
            (4.9, PerformanceBand.NEEDS_WORK),
            (1.0, PerformanceBand.NEEDS_WORK),
            (0.0, PerformanceBand.NEEDS_WORK),
        ],
    )
    def test_from_score_mapping(self, score: float, expected_band: PerformanceBand) -> None:
        assert PerformanceBand.from_score(score) == expected_band


class TestDimensionSummary:
    """Tests for DimensionSummary schema and validation."""

    def test_valid_dimension_summary_and_ten_scale_derivation(self) -> None:
        dim = DimensionSummary(
            dimension_name="technical_accuracy",
            average_score=4.0,
            top_strengths=["Accurate explanation of SQLite WAL mode"],
            common_gaps=["Did not mention locking mechanisms"],
        )
        assert dim.dimension_name == "technical_accuracy"
        assert dim.average_score == 4.0
        # Automatically populated from average_score * 2.0
        assert dim.ten_scale_score == 8.0

    @pytest.mark.parametrize("invalid_score", [0.9, 0.0, -1.0, 5.1, 10.0])
    def test_dimension_summary_score_bounds(self, invalid_score: float) -> None:
        with pytest.raises(ValidationError):
            DimensionSummary(
                dimension_name="implementation_depth",
                average_score=invalid_score,
            )


class TestTopicPerformance:
    """Tests for TopicPerformance schema and validation."""

    def test_valid_topic_performance(self) -> None:
        tp = TopicPerformance(
            topic_name="Persistence Layer",
            turns_count=2,
            average_score=8.5,
            status="proficient",
            strengths=["Understands SQLite checkpointer"],
            weaknesses=[],
            questions_asked=["Explain SQLite WAL configuration"],
        )
        assert tp.topic_name == "Persistence Layer"
        assert tp.average_score == 8.5
        assert tp.status == "proficient"
        assert tp.turns_count == 2

    def test_invalid_status_raises_validation_error(self) -> None:
        with pytest.raises(ValidationError):
            TopicPerformance(
                topic_name="RAG Search",
                turns_count=1,
                average_score=6.0,
                status="average",  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize("invalid_score", [-0.1, 10.1, 15.0])
    def test_invalid_average_score_bounds(self, invalid_score: float) -> None:
        with pytest.raises(ValidationError):
            TopicPerformance(
                topic_name="Architecture",
                turns_count=1,
                average_score=invalid_score,
                status="proficient",
            )


class TestEvidenceHighlightAndDiscrepancy:
    """Tests for EvidenceHighlight and DiscrepancyExplanation models."""

    def test_valid_evidence_highlight(self) -> None:
        hl = EvidenceHighlight(
            claim_quote="We use SQLite in WAL mode",
            verdict=ClaimVerdict.SUPPORTED,
            file_path="backend/app/interview/checkpointer.py",
            start_line=25,
            end_line=45,
            symbol_name="get_checkpointer",
            snippet="conn.execute('PRAGMA journal_mode=WAL;')",
            explanation="Corroborated by actual SQLite initialization.",
        )
        assert hl.verdict == ClaimVerdict.SUPPORTED
        assert hl.file_path == "backend/app/interview/checkpointer.py"
        assert hl.start_line == 25

    def test_valid_discrepancy_explanation(self) -> None:
        disc = DiscrepancyExplanation(
            topic="Persistence Layer",
            candidate_assertion="We use an external Redis cluster for checkpoints",
            codebase_reality="Checkpoints use local embedded SQLite via SqliteSaver",
            citation=_sample_citation(),
            severity=DiscrepancySeverity.CRITICAL,
            conceptual_explanation=(
                "External key-value stores add network roundtrips and operational dependencies, "
                "whereas local SQLite provides embedded ACID durability."
            ),
            remediation_advice="Review checkpointer.py to understand SqliteSaver configuration.",
        )
        assert disc.topic == "Persistence Layer"
        assert disc.severity == DiscrepancySeverity.CRITICAL
        assert disc.citation.file_path == "backend/app/interview/checkpointer.py"


class TestRetryPracticeQuestionAndScorecard:
    """Tests for RetryPracticeQuestion and TurnScorecard."""

    def test_valid_retry_practice_question(self) -> None:
        rq = RetryPracticeQuestion(
            question_id="retry_1",
            topic="Persistence Layer",
            target_weakness="Clarifying local SQLite vs distributed cache persistence",
            prompt="How does GrillMe ensure in-progress interviews survive process restarts?",
            difficulty="medium",
            hint="Consider SQLite PRAGMA journal_mode=WAL and LangGraph thread_id.",
            code_reference_file="backend/app/interview/checkpointer.py",
        )
        assert rq.question_id == "retry_1"
        assert rq.topic == "Persistence Layer"
        assert rq.difficulty == "medium"

    def test_valid_turn_scorecard(self) -> None:
        sc = TurnScorecard(
            turn_index=0,
            topic="Persistence",
            question="Explain the checkpointer.",
            candidate_answer_excerpt="We use SQLite with WAL mode...",
            overall_score=8.0,
            correctness=True,
            is_follow_up=False,
            key_strengths=["Mentioned WAL mode"],
            key_gaps=[],
        )
        assert sc.turn_index == 0
        assert sc.overall_score == 8.0
        assert sc.correctness is True


class TestComprehensiveReport:
    """Tests for ComprehensiveReport and its backward compatibility adapter."""

    def _sample_report(self) -> ComprehensiveReport:
        dim = DimensionSummary(
            dimension_name="technical_accuracy",
            average_score=4.0,
            top_strengths=["Sound persistence knowledge"],
        )
        topic_1 = TopicPerformance(
            topic_name="Persistence",
            turns_count=1,
            average_score=8.5,
            status="proficient",
            strengths=["Clear explanation"],
        )
        topic_2 = TopicPerformance(
            topic_name="Ingestion",
            turns_count=1,
            average_score=5.5,
            status="needs_improvement",
            weaknesses=["Did not explain AST filtering"],
        )
        return ComprehensiveReport(
            interview_id="int_rep_test_1",
            repo_id="owner/repo",
            candidate_id="dev_user",
            created_at="2026-11-06T18:00:00Z",
            completed_at="2026-11-06T18:15:00Z",
            total_turns=2,
            overall_score=7.0,
            performance_band=PerformanceBand.PROFICIENT,
            executive_summary=(
                "Candidate demonstrated solid understanding of state persistence, "
                "but showed room for growth in AST parsing mechanics."
            ),
            key_strengths=["Proficient in SQLite persistence"],
            critical_growth_areas=["AST parser boundary traversal"],
            dimensional_breakdown=[dim],
            topic_breakdowns=[topic_1, topic_2],
            evidence_highlights=[],
            discrepancy_explanations=[],
            retry_questions=[],
            actionable_recommendations=["Review tree-sitter AST extraction logic."],
            turn_scorecards=[],
        )

    def test_comprehensive_report_serialization_roundtrip(self) -> None:
        report = self._sample_report()
        dumped = report.model_dump()
        reconstructed = ComprehensiveReport.model_validate(dumped)

        assert reconstructed.interview_id == report.interview_id
        assert reconstructed.repo_id == report.repo_id
        assert reconstructed.overall_score == report.overall_score
        assert reconstructed.performance_band == PerformanceBand.PROFICIENT
        assert len(reconstructed.topic_breakdowns) == 2

    def test_auto_derivation_of_topic_lists_and_band(self) -> None:
        # Construct raw dict omitting performance_band, weak_topics, strong_topics
        raw_data = {
            "interview_id": "int_rep_test_2",
            "repo_id": "owner/repo",
            "created_at": "2026-11-06T18:00:00Z",
            "completed_at": "2026-11-06T18:15:00Z",
            "total_turns": 2,
            "overall_score": 7.5,
            "executive_summary": "Solid technical performance overall.",
            "topic_breakdowns": [
                {
                    "topic_name": "Architecture",
                    "turns_count": 1,
                    "average_score": 8.0,
                    "status": "proficient",
                },
                {
                    "topic_name": "Error Handling",
                    "turns_count": 1,
                    "average_score": 6.0,
                    "status": "needs_improvement",
                },
            ],
        }
        report = ComprehensiveReport.model_validate(raw_data)
        # Verify performance_band derived from 7.5 -> PROFICIENT
        assert report.performance_band == PerformanceBand.PROFICIENT
        # Verify weak and strong topics automatically partitioned
        assert "Architecture" in report.strong_topics
        assert "Error Handling" in report.weak_topics

    def test_to_final_report_result_backward_compatibility(self) -> None:
        report = self._sample_report()
        final_result = report.to_final_report_result()

        assert isinstance(final_result, FinalReportResult)
        assert final_result.interview_id == report.interview_id
        assert final_result.repo_id == report.repo_id
        assert final_result.total_turns == report.total_turns
        assert final_result.average_score == report.overall_score
        assert "Persistence" in final_result.strong_topics
        assert "Ingestion" in final_result.weak_topics
        assert final_result.summary == report.executive_summary
        assert final_result.recommendations == report.actionable_recommendations
        assert final_result.completed_at == report.completed_at

    @pytest.mark.parametrize("invalid_score", [-0.1, 10.1, 12.0])
    def test_overall_score_boundary_validation(self, invalid_score: float) -> None:
        with pytest.raises(ValidationError):
            ComprehensiveReport(
                interview_id="int_1",
                repo_id="owner/repo",
                created_at="2026-11-06T18:00:00Z",
                completed_at="2026-11-06T18:15:00Z",
                total_turns=1,
                overall_score=invalid_score,
                executive_summary="Summary",
            )
