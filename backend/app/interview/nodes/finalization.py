"""Interview finalization and report aggregation node."""

from typing import Any

from langchain_core.runnables.config import RunnableConfig

from backend.app.interview.engine.base import BaseInterviewEngine
from backend.app.interview.engine.mock import MockInterviewEngine
from backend.app.interview.state import InterviewState, now_iso


def node_finalize_report(
    state: InterviewState,
    config: RunnableConfig | None = None,
    engine: BaseInterviewEngine | None = None,
) -> dict[str, Any]:
    """Compile overall interview results and produce a structured final report.

    Transitions graph status to 'completed'.
    """
    active_engine = engine or MockInterviewEngine()
    if config:
        cfg_engine = config.get("configurable", {}).get("engine")
        if isinstance(cfg_engine, BaseInterviewEngine):
            active_engine = cfg_engine

    report = active_engine.generate_report(
        interview_id=state["interview_id"],
        repo_id=state["repo_id"],
        turns=state.get("turns", []),
    )

    return {
        "status": "completed",
        "overall_score": report.average_score,
        "summary_report": report.model_dump(),
        "updated_at": now_iso(),
    }
