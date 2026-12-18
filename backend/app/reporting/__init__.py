"""Reporting and performance synthesis subsystem for GrillMe."""

from backend.app.reporting.markdown_exporter import (
    export_report_to_markdown,
)
from backend.app.reporting.models import (
    ClaimReviewItem,
    ComprehensiveReport,
    ConceptFinding,
    DimensionSummary,
    DiscrepancyExplanation,
    EvidenceHighlight,
    ExecutiveAssessment,
    InterviewCoverageAnalysis,
    PerformanceBand,
    RetryPracticeQuestion,
    RevisionRoadmapItem,
    StageCoverageSummary,
    SuggestedAnswerOutline,
    TopicPerformance,
    TurnScorecard,
)
from backend.app.reporting.prompts import (
    REPORT_GROUNDING_DIRECTIVE,
    REPORT_INJECTION_DIRECTIVE,
    REPORT_SYNTHESIS_SYSTEM_PROMPT,
    RETRY_QUESTION_SYSTEM_PROMPT,
    build_report_synthesis_prompt,
    build_retry_questions_prompt,
    format_discrepancies_for_report,
    format_turns_for_report,
    sanitize_untrusted_text,
)
from backend.app.reporting.synthesizer import (
    BaseReportSynthesizer,
    DeterministicReportSynthesizer,
    MockReportSynthesizer,
)

__all__ = [
    "BaseReportSynthesizer",
    "ClaimReviewItem",
    "ComprehensiveReport",
    "ConceptFinding",
    "DeterministicReportSynthesizer",
    "DimensionSummary",
    "DiscrepancyExplanation",
    "EvidenceHighlight",
    "ExecutiveAssessment",
    "InterviewCoverageAnalysis",
    "MockReportSynthesizer",
    "PerformanceBand",
    "REPORT_GROUNDING_DIRECTIVE",
    "REPORT_INJECTION_DIRECTIVE",
    "REPORT_SYNTHESIS_SYSTEM_PROMPT",
    "RETRY_QUESTION_SYSTEM_PROMPT",
    "RetryPracticeQuestion",
    "RevisionRoadmapItem",
    "StageCoverageSummary",
    "SuggestedAnswerOutline",
    "TopicPerformance",
    "TurnScorecard",
    "build_report_synthesis_prompt",
    "build_retry_questions_prompt",
    "export_report_to_markdown",
    "format_discrepancies_for_report",
    "format_turns_for_report",
    "sanitize_untrusted_text",
]
