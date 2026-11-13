"""LangGraph interview state machine definition and graph compilation."""

from typing import Any

from langchain_core.runnables.config import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from backend.app.evaluation.pipeline import EvaluationPipeline
from backend.app.interview.engine.base import BaseInterviewEngine
from backend.app.interview.nodes.answer import node_await_answer
from backend.app.interview.nodes.context import node_retrieve_context
from backend.app.interview.nodes.evaluation import node_evaluate_answer
from backend.app.interview.nodes.finalization import node_finalize_report
from backend.app.interview.nodes.progression import route_progression
from backend.app.interview.nodes.question import node_generate_question
from backend.app.interview.state import InterviewState
from backend.app.rag.services.retrieval_service import RetrievalService
from backend.app.reporting.synthesizer import (
    BaseReportSynthesizer,
    DeterministicReportSynthesizer,
)


def build_interview_graph(
    retrieval_service: RetrievalService | None = None,
    engine: BaseInterviewEngine | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    pipeline: EvaluationPipeline | None = None,
    synthesizer: BaseReportSynthesizer | None = None,
) -> CompiledStateGraph[InterviewState, Any, Any, Any]:
    """Build and compile the GrillMe interview StateGraph.

    Args:
        retrieval_service: Optional RAG RetrievalService for code context retrieval.
        engine: Optional interview engine for question generation, evaluation, and reporting.
        checkpointer: Optional LangGraph BaseCheckpointSaver (e.g. SqliteSaver).
        pipeline: Optional EvaluationPipeline for fact-checking candidate answers.
        synthesizer: Optional BaseReportSynthesizer for post-interview performance reports.

    Returns:
        A compiled StateGraph ready to invoke or stream with thread_id configs.
    """
    builder: StateGraph[InterviewState, Any, Any, Any] = StateGraph(InterviewState)

    active_pipeline = pipeline
    if active_pipeline is None and retrieval_service is not None:
        active_pipeline = EvaluationPipeline(retrieval_service=retrieval_service)

    active_synthesizer: BaseReportSynthesizer = synthesizer or DeterministicReportSynthesizer()

    def retrieve_context_step(state: InterviewState, config: RunnableConfig) -> dict[str, Any]:
        return node_retrieve_context(state, config=config, retrieval_service=retrieval_service)

    def generate_question_step(state: InterviewState, config: RunnableConfig) -> dict[str, Any]:
        return node_generate_question(state, config=config, engine=engine)

    def await_answer_step(state: InterviewState, config: RunnableConfig) -> dict[str, Any]:
        return node_await_answer(state, config=config)

    def evaluate_answer_step(state: InterviewState, config: RunnableConfig) -> dict[str, Any]:
        return node_evaluate_answer(
            state, config=config, engine=engine, pipeline=active_pipeline
        )

    def finalize_report_step(state: InterviewState, config: RunnableConfig) -> dict[str, Any]:
        return node_finalize_report(
            state, config=config, engine=engine, synthesizer=active_synthesizer
        )

    builder.add_node("retrieve_context", retrieve_context_step)
    builder.add_node("generate_question", generate_question_step)
    builder.add_node("await_answer", await_answer_step)
    builder.add_node("evaluate_answer", evaluate_answer_step)
    builder.add_node("finalize_report", finalize_report_step)

    builder.add_edge(START, "retrieve_context")
    builder.add_edge("retrieve_context", "generate_question")
    builder.add_edge("generate_question", "await_answer")
    builder.add_edge("await_answer", "evaluate_answer")
    builder.add_conditional_edges("evaluate_answer", route_progression)
    builder.add_edge("finalize_report", END)

    return builder.compile(checkpointer=checkpointer)


__all__ = [
    "build_interview_graph",
    "node_await_answer",
    "node_evaluate_answer",
    "node_finalize_report",
    "node_generate_question",
    "node_retrieve_context",
    "route_progression",
]
