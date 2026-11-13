"""Unit tests for the Phase 5 Markdown report exporter."""

from backend.app.evaluation.models import (
    ClaimVerdict,
    DiscrepancySeverity,
    EvidenceCitation,
)
from backend.app.reporting.markdown_exporter import (
    _escape_table_cell,
    _sanitize_text,
    export_report_to_markdown,
)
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


def _build_full_test_report() -> ComprehensiveReport:
    """Helper to build a complete ComprehensiveReport covering all sections."""
    dim1 = DimensionSummary(
        dimension_name="technical_accuracy",
        average_score=4.5,
        ten_scale_score=9.0,
        top_strengths=["Accurate AST node visitor traversal"],
        common_gaps=[],
        rationale_summary="Strong factual accuracy across parser implementations.",
    )
    dim2 = DimensionSummary(
        dimension_name="implementation_depth",
        average_score=3.5,
        ten_scale_score=7.0,
        top_strengths=["Explained tree-sitter bindings"],
        common_gaps=["Did not explain chunk size limits"],
        rationale_summary="Moderate depth in repository indexing.",
    )

    topic1 = TopicPerformance(
        topic_name="Persistence Layer",
        turns_count=2,
        average_score=8.5,
        status="proficient",
        strengths=["Detailed knowledge of SQLite WAL"],
        weaknesses=[],
        questions_asked=["Explain SQLite WAL configuration in GrillMe."],
    )
    topic2 = TopicPerformance(
        topic_name="Ingestion Pipeline",
        turns_count=1,
        average_score=5.5,
        status="needs_improvement",
        strengths=["Knows tree-sitter exists"],
        weaknesses=["Did not explain AST boundary traversal"],
        questions_asked=["Explain AST chunking rules."],
    )

    cit = EvidenceCitation(
        file_path="backend/app/interview/checkpointer.py",
        start_line=25,
        end_line=45,
        symbol_name="get_checkpointer",
        snippet="conn.execute('PRAGMA journal_mode=WAL;')",
    )

    hl = EvidenceHighlight(
        claim_quote="We use SQLite in WAL mode for ACID transactions",
        verdict=ClaimVerdict.SUPPORTED,
        file_path="backend/app/interview/checkpointer.py",
        start_line=25,
        end_line=45,
        symbol_name="get_checkpointer",
        snippet="conn.execute('PRAGMA journal_mode=WAL;')",
        explanation="Corroborated by actual SQLite initialization.",
    )

    disc = DiscrepancyExplanation(
        topic="Persistence Layer",
        candidate_assertion="We use Redis clusters for session state",
        codebase_reality="State storage uses embedded SQLite SqliteSaver",
        citation=cit,
        severity=DiscrepancySeverity.CRITICAL,
        conceptual_explanation=(
            "External key-value stores add network roundtrips and operational dependencies."
        ),
        remediation_advice="Review checkpointer.py to understand SqliteSaver configuration.",
    )

    rq = RetryPracticeQuestion(
        question_id="retry_1",
        topic="Persistence Layer",
        target_weakness="Contradiction regarding state persistence engine",
        prompt="Explain how GrillMe uses embedded SQLite rather than Redis for checkpoints.",
        difficulty="senior",
        hint="Review checkpointer.py and examine the SqliteSaver initialization.",
        code_reference_file="backend/app/interview/checkpointer.py",
    )

    sc1 = TurnScorecard(
        turn_index=0,
        topic="Persistence Layer",
        question="Explain SQLite checkpointer configuration.",
        candidate_answer_excerpt="We use SQLite with WAL journal mode...",
        overall_score=8.5,
        correctness=True,
        is_follow_up=False,
        key_strengths=["Accurate SQLite WAL explanation"],
        key_gaps=[],
    )
    sc2 = TurnScorecard(
        turn_index=1,
        topic="Ingestion Pipeline",
        question="How does tree-sitter chunk Python code?",
        candidate_answer_excerpt="It splits files every 500 characters...",
        overall_score=5.5,
        correctness=False,
        is_follow_up=False,
        key_strengths=[],
        key_gaps=["Did not mention AST node boundaries"],
    )

    return ComprehensiveReport(
        interview_id="int_md_test_1",
        repo_id="test-org/test-repo",
        candidate_id="dev_candidate_1",
        created_at="2026-11-06T18:00:00Z",
        completed_at="2026-11-06T18:25:00Z",
        total_turns=2,
        overall_score=7.0,
        performance_band=PerformanceBand.PROFICIENT,
        executive_summary=(
            "Candidate demonstrated proficient architectural understanding of persistence, "
            "with actionable growth opportunities in AST ingestion."
        ),
        key_strengths=["Proficient in SQLite persistence", "Clear component boundaries"],
        critical_growth_areas=["AST chunking mechanics", "Failure mode awareness"],
        dimensional_breakdown=[dim1, dim2],
        topic_breakdowns=[topic1, topic2],
        weak_topics=["Ingestion Pipeline"],
        strong_topics=["Persistence Layer"],
        evidence_highlights=[hl],
        discrepancy_explanations=[disc],
        retry_questions=[rq],
        actionable_recommendations=[
            "Review tree-sitter AST parsing logic.",
            "Study checkpointer.py SqliteSaver configuration.",
        ],
        turn_scorecards=[sc1, sc2],
    )


class TestMarkdownExporter:
    """Tests for the GitHub-Flavored Markdown report exporter."""

    def test_export_complete_report_structure(self) -> None:
        report = _build_full_test_report()
        md = export_report_to_markdown(report)

        # Header and Overview
        assert "# Technical Interview Performance Report: test-org/test-repo" in md
        assert "## Overview" in md
        assert "**Interview ID:** `int_md_test_1`" in md
        assert "**Candidate:** dev_candidate_1" in md
        assert "**Overall Performance:** **7.0 / 10.0** (Proficient)" in md

        # Executive Summary
        assert "## Executive Summary" in md
        assert "> Candidate demonstrated proficient architectural understanding" in md

        # Dimension Breakdown Table
        assert "## Core Dimension Breakdown" in md
        assert "| Rubric Dimension | Score (1-5) | Score (0-10) | Strengths | Gaps |" in md
        assert "**Technical Accuracy**" in md
        assert "**Implementation Depth**" in md

        # Topic Performance Table
        assert "## Topic Performance" in md
        assert "| Topic / Module | Turns | Average Score | Status | Key Observations |" in md
        assert "**Persistence Layer**" in md
        assert "**Ingestion Pipeline**" in md
        assert "**Proficient**" in md
        assert "*Needs Work*" in md

        # Strengths and Growth Areas
        assert "## Key Technical Strengths" in md
        assert "- Proficient in SQLite persistence" in md
        assert "## Critical Areas for Growth" in md
        assert "- AST chunking mechanics" in md

        # Evidence Highlights
        assert "## Codebase Evidence Highlights" in md
        expected_ev_heading = (
            "### Evidence #1: [SUPPORTED] `get_checkpointer` in "
            "`backend/app/interview/checkpointer.py` (lines 25-45)"
        )
        assert expected_ev_heading in md
        assert "```" in md
        assert "conn.execute('PRAGMA journal_mode=WAL;')" in md

        # Discrepancies
        assert "## Codebase Discrepancies & Reality Explanations" in md
        assert "### Discrepancy #1: Persistence Layer [Severity: CRITICAL]" in md
        assert "We use Redis clusters for session state" in md
        assert "State storage uses embedded SQLite SqliteSaver" in md
        assert "`backend/app/interview/checkpointer.py` (lines 25-45)" in md

        # Retry Practice Questions
        assert "## Targeted Practice & Retry Questions" in md
        assert "### Question 1 [Senior] — Persistence Layer" in md
        assert "Review checkpointer.py" in md

        # Actionable Recommendations
        assert "## Actionable Recommendations" in md
        assert "1. Review tree-sitter AST parsing logic." in md
        assert "2. Study checkpointer.py SqliteSaver configuration." in md

        # Turn Scorecards
        assert "## Turn-by-Turn Scorecards" in md
        assert "### Turn #1: Persistence Layer — Score: 8.5/10" in md
        assert "### Turn #2: Ingestion Pipeline — Score: 5.5/10" in md

    def test_empty_report_renders_graceful_fallbacks(self) -> None:
        empty_report = ComprehensiveReport(
            interview_id="int_empty",
            repo_id="test-org/empty-repo",
            created_at="2026-11-06T18:00:00Z",
            completed_at="2026-11-06T18:05:00Z",
            total_turns=0,
            overall_score=0.0,
            performance_band=PerformanceBand.NEEDS_WORK,
            executive_summary="No turns completed.",
        )

        md = export_report_to_markdown(empty_report)

        assert "# Technical Interview Performance Report: test-org/empty-repo" in md
        assert "**Overall Performance:** **0.0 / 10.0** (Needs_work)" in md
        assert "*No dimensional breakdown data available.*" in md
        assert "*No topic evaluations recorded.*" in md
        assert "*No specific code citations recorded for this interview session.*" in md
        assert "*No factual codebase contradictions were detected during this interview.*" in md
        assert "*No turn scorecards recorded.*" in md

    def test_table_cell_escaping(self) -> None:
        # Pipe characters in answers or strengths should be escaped
        raw_text = "Feature A | Feature B\r\nLine 2"
        escaped = _escape_table_cell(raw_text)
        assert "\\|" in escaped
        assert "\n" not in escaped
        assert "\r" not in escaped

    def test_script_tag_sanitization(self) -> None:
        malicious = "<script>alert('xss')</script>"
        sanitized = _sanitize_text(malicious)
        assert "<script" not in sanitized
        assert "&lt;script" in sanitized

    def test_deterministic_markdown_export(self) -> None:
        report = _build_full_test_report()
        md1 = export_report_to_markdown(report)
        md2 = export_report_to_markdown(report)
        assert md1 == md2
