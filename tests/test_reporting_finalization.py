"""Unit and integration tests for interview report finalization node integration."""

from typing import Any

from langchain_core.runnables.config import RunnableConfig

from backend.app.interview.nodes.finalization import node_finalize_report
from backend.app.interview.state import (
    InterviewState,
    create_initial_interview_state,
)
from backend.app.reporting.models import (
    ComprehensiveReport,
    PerformanceBand,
)
from backend.app.reporting.synthesizer import (
    DeterministicReportSynthesizer,
    MockReportSynthesizer,
)


def _make_sample_state(
    interview_id: str = "int_fin_test",
    repo_id: str = "test-owner/test-repo",
    status: str = "in_progress",
    turns: list[dict[str, Any]] | None = None,
) -> InterviewState:
    """Helper to construct an InterviewState for finalization tests."""
    state = create_initial_interview_state(interview_id=interview_id, repo_id=repo_id)
    state["status"] = status  # type: ignore[typeddict-item]
    if turns is not None:
        state["turns"] = turns  # type: ignore[typeddict-item]
    return state


class TestReportFinalizationNode:
    """Tests for node_finalize_report and state transition."""

    def test_finalization_produces_comprehensive_report_and_completes(self) -> None:
        turns = [
            {
                "turn_index": 0,
                "topic": "Persistence",
                "question": "Explain SQLite WAL mode",
                "candidate_answer": "We enable WAL mode for concurrent readers and writers.",
                "is_follow_up": False,
                "evaluation": {
                    "overall_score": 8.0,
                    "overall_turn_score": 8.0,
                    "correctness": True,
                    "strengths": ["Clear explanation of WAL mode"],
                    "weaknesses": [],
                    "feedback": "Strong answer",
                },
            },
            {
                "turn_index": 1,
                "topic": "Ingestion",
                "question": "How does tree-sitter parse Python?",
                "candidate_answer": "It builds an AST and traverses node types.",
                "is_follow_up": False,
                "evaluation": {
                    "overall_score": 7.0,
                    "overall_turn_score": 7.0,
                    "correctness": True,
                    "strengths": ["Understands AST traversal"],
                    "weaknesses": [],
                    "feedback": "Solid answer",
                },
            },
        ]
        state = _make_sample_state(turns=turns)

        result = node_finalize_report(state)

        assert result["status"] == "completed"
        # Overall score = (8.0 + 7.0) / 2 = 7.5
        assert result["overall_score"] == 7.5
        assert "summary_report" in result
        summary = result["summary_report"]
        assert summary["overall_score"] == 7.5
        assert summary["performance_band"] == PerformanceBand.PROFICIENT.value
        assert summary["total_turns"] == 2
        assert len(summary["topic_breakdowns"]) == 2

        # Verify legacy Phase 3 keys are preserved in summary_report
        assert summary["average_score"] == 7.5
        assert "summary" in summary
        assert "recommendations" in summary

        # Verify ComprehensiveReport can be validated from the dictionary
        parsed = ComprehensiveReport.model_validate(summary)
        assert parsed.interview_id == state["interview_id"]
        assert parsed.repo_id == state["repo_id"]

    def test_finalization_avoids_duplicate_generation(self) -> None:
        existing_report = {
            "interview_id": "int_already_done",
            "repo_id": "test-owner/test-repo",
            "total_turns": 1,
            "overall_score": 9.0,
            "performance_band": "exceptional",
            "executive_summary": "Pre-computed summary",
            "weak_topics": [],
            "strong_topics": ["Persistence"],
            "created_at": "2026-11-06T18:00:00Z",
            "completed_at": "2026-11-06T18:15:00Z",
        }
        state = _make_sample_state(status="completed")
        state["summary_report"] = existing_report
        state["overall_score"] = 9.0

        result = node_finalize_report(state)

        assert result["status"] == "completed"
        assert result["overall_score"] == 9.0
        assert result["summary_report"] == existing_report

    def test_finalization_with_empty_interview(self) -> None:
        state = _make_sample_state(turns=[])

        result = node_finalize_report(state)

        assert result["status"] == "completed"
        assert result["overall_score"] == 0.0
        summary = result["summary_report"]
        assert summary["total_turns"] == 0
        assert summary["performance_band"] == PerformanceBand.NEEDS_WORK.value
        assert summary["topic_breakdowns"] == []

    def test_finalization_with_config_override_synthesizer(self) -> None:
        override_report = ComprehensiveReport(
            interview_id="int_override",
            repo_id="test-owner/test-repo",
            created_at="2026-11-06T18:00:00Z",
            completed_at="2026-11-06T18:10:00Z",
            total_turns=1,
            overall_score=9.9,
            executive_summary="Custom mock executive summary",
        )
        mock_syn = MockReportSynthesizer(override_report=override_report)

        config: RunnableConfig = {"configurable": {"synthesizer": mock_syn}}
        state = _make_sample_state()

        result = node_finalize_report(state, config=config)

        assert result["status"] == "completed"
        assert result["overall_score"] == 9.9
        assert result["summary_report"]["executive_summary"] == "Custom mock executive summary"

    def test_finalization_preserves_synthesizer_injection(self) -> None:
        custom_syn = DeterministicReportSynthesizer()
        state = _make_sample_state(turns=[])

        result = node_finalize_report(state, synthesizer=custom_syn)

        assert result["status"] == "completed"
        assert result["overall_score"] == 0.0
