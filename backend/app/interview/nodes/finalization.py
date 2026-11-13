"""Interview finalization and report aggregation node."""

from typing import Any

from langchain_core.runnables.config import RunnableConfig

from backend.app.interview.engine.base import BaseInterviewEngine
from backend.app.interview.state import InterviewState, now_iso
from backend.app.reporting.synthesizer import (
    BaseReportSynthesizer,
    DeterministicReportSynthesizer,
)


def node_finalize_report(
    state: InterviewState,
    config: RunnableConfig | None = None,
    engine: BaseInterviewEngine | None = None,
    synthesizer: BaseReportSynthesizer | None = None,
) -> dict[str, Any]:
    """Compile overall interview results and produce a structured final report.

    Synthesizes a ComprehensiveReport using DeterministicReportSynthesizer,
    preserves Phase 3 FinalReportResult backward-compatibility keys,
    and transitions graph status to 'completed'.
    """
    # Avoid duplicate report generation if already finalized
    if state.get("summary_report") and state.get("status") == "completed":
        return {
            "status": "completed",
            "overall_score": state.get("overall_score", 0.0),
            "summary_report": state["summary_report"],
            "updated_at": state.get("updated_at") or now_iso(),
        }

    # Resolve active synthesizer
    active_synthesizer: BaseReportSynthesizer = synthesizer or DeterministicReportSynthesizer()
    if config:
        cfg_syn = config.get("configurable", {}).get("synthesizer")
        if isinstance(cfg_syn, BaseReportSynthesizer):
            active_synthesizer = cfg_syn

    report = active_synthesizer.synthesize_from_state(state)
    report_dict = report.model_dump()

    # Preserve legacy FinalReportResult keys for 100% backward compatibility
    report_dict["average_score"] = report.overall_score
    report_dict["summary"] = report.executive_summary
    report_dict["recommendations"] = report.actionable_recommendations

    return {
        "status": "completed",
        "overall_score": report.overall_score,
        "summary_report": report_dict,
        "updated_at": now_iso(),
    }
