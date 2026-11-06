"""Tests for GrillMe Phase 4 LangGraph node integration, adaptive probing, and follow-up routing."""

from typing import cast
from unittest.mock import MagicMock

from langgraph.checkpoint.sqlite import SqliteSaver

from backend.app.evaluation.evaluator import (
    FactCheckingEvaluator,
    MockEvaluator,
)
from backend.app.evaluation.models import (
    ClaimVerdict,
    DiscrepancyReport,
    DiscrepancySeverity,
    EnhancedEvaluationResult,
    EvidenceCitation,
)
from backend.app.evaluation.pipeline import EvaluationPipeline
from backend.app.interview.checkpointer import make_thread_config
from backend.app.interview.engine.mock import MockInterviewEngine
from backend.app.interview.graph import build_interview_graph
from backend.app.interview.models import InterviewResponse
from backend.app.interview.nodes.evaluation import node_evaluate_answer
from backend.app.interview.nodes.progression import route_progression
from backend.app.interview.nodes.question import node_generate_question
from backend.app.interview.state import (
    InterviewState,
    create_initial_interview_state,
)
from backend.app.rag.models import QueryResult, SearchResponse
from backend.app.rag.services.retrieval_service import RetrievalService


def _create_sample_chunk_result() -> QueryResult:
    """Construct sample QueryResult representing SQLite checkpointer evidence."""
    return QueryResult(
        chunk_id="owner/repo:backend/app/interview/checkpointer.py:function:get_checkpointer:25:abc",
        repo_id="owner/repo",
        file_path="backend/app/interview/checkpointer.py",
        language="python",
        chunk_type="function",
        symbol_name="get_checkpointer",
        start_line=25,
        end_line=45,
        content=(
            "def get_checkpointer(db_path: str):\n"
            "    conn = sqlite3.connect(db_path)\n"
            "    conn.execute('PRAGMA journal_mode=WAL;')\n"
            "    return SqliteSaver(conn)"
        ),
        distance=0.08,
        score=0.92,
        metadata={},
    )


class TestEvaluationNodeIntegration:
    """Tests for node_evaluate_answer integration with EvaluationPipeline."""

    def test_pipeline_evaluates_and_stores_enhanced_result_in_state(self) -> None:
        mock_retrieval = MagicMock(spec=RetrievalService)
        mock_retrieval.resolve_repo_id.return_value = "owner/repo"
        mock_retrieval.search.return_value = SearchResponse(
            repo_id="owner/repo",
            query="test",
            total_results=1,
            results=[_create_sample_chunk_result()],
        )

        pipeline = EvaluationPipeline(
            retrieval_service=mock_retrieval,
            evaluator=FactCheckingEvaluator(),
        )

        state = create_initial_interview_state(
            interview_id="int_test_1",
            repo_id="owner/repo",
            max_turns=3,
            max_follow_ups=2,
        )
        state["current_question"] = "Explain the state persistence layer."
        state["latest_answer"] = (
            "The checkpointer uses SQLite in WAL mode for persistent checkpoints."
        )

        update = node_evaluate_answer(state, pipeline=pipeline)

        assert "turns" in update
        assert len(update["turns"]) == 1
        turn_eval = update["turns"][0]["evaluation"]
        assert turn_eval is not None
        assert turn_eval["overall_score"] >= 6.5
        assert "dimensions" in turn_eval
        assert "verifications" in turn_eval
        assert update["latest_evaluation"] == turn_eval

    def test_fallback_to_engine_when_pipeline_not_configured(self) -> None:
        state = create_initial_interview_state(
            interview_id="int_test_2",
            repo_id="owner/repo",
            max_turns=3,
        )
        state["current_question"] = "Explain the system architecture."
        state["latest_answer"] = (
            "We decouple the system into modules using interfaces and clear boundaries."
        )

        # Pipeline is None; should fall back to MockInterviewEngine
        update = node_evaluate_answer(state, engine=MockInterviewEngine(), pipeline=None)
        assert len(update["turns"]) == 1
        assert update["latest_evaluation"] is not None
        assert update["latest_evaluation"]["overall_score"] > 0.0


class TestAdaptiveFollowUpRouting:
    """Tests for adaptive follow-up decisions, routing, and turn limits."""

    def test_supported_answer_advances_turn_without_follow_up(self) -> None:
        mock_retrieval = MagicMock(spec=RetrievalService)
        mock_retrieval.resolve_repo_id.return_value = "owner/repo"
        mock_retrieval.search.return_value = SearchResponse(
            repo_id="owner/repo",
            query="",
            total_results=1,
            results=[_create_sample_chunk_result()],
        )

        pipeline = EvaluationPipeline(
            retrieval_service=mock_retrieval,
            evaluator=FactCheckingEvaluator(),
        )

        state = create_initial_interview_state(
            interview_id="int_test_3",
            repo_id="owner/repo",
            max_turns=3,
            max_follow_ups=2,
        )
        state["current_turn"] = 0
        state["follow_up_count"] = 0
        state["current_question"] = "How does persistence work?"
        state["latest_answer"] = (
            "The checkpointer connects to SQLite and executes PRAGMA journal_mode=WAL."
        )

        update = node_evaluate_answer(state, pipeline=pipeline)

        # Supported answer should not trigger follow-up
        assert update["follow_up_count"] == 0
        assert update["current_turn"] == 1

        # State check for route_progression
        mock_next_state = dict(state)
        mock_next_state.update(update)
        next_step = route_progression(cast(InterviewState, mock_next_state))
        assert next_step == "retrieve_context"

    def test_contradicted_claim_triggers_adaptive_follow_up(self) -> None:
        mock_retrieval = MagicMock(spec=RetrievalService)
        mock_retrieval.resolve_repo_id.return_value = "owner/repo"
        mock_retrieval.search.return_value = SearchResponse(
            repo_id="owner/repo",
            query="",
            total_results=1,
            results=[_create_sample_chunk_result()],
        )

        pipeline = EvaluationPipeline(
            retrieval_service=mock_retrieval,
            evaluator=FactCheckingEvaluator(),
        )

        state = create_initial_interview_state(
            interview_id="int_test_4",
            repo_id="owner/repo",
            max_turns=3,
            max_follow_ups=2,
        )
        state["current_turn"] = 0
        state["follow_up_count"] = 0
        state["current_topic"] = "Persistence"
        state["current_question"] = "What database is used for persistence?"
        # Contradicted assertion: claiming Redis when evidence uses SQLite
        state["latest_answer"] = (
            "The application uses an external Redis cluster for all session checkpoints."
        )

        update = node_evaluate_answer(state, pipeline=pipeline)

        # Contradiction should warrant a follow-up
        assert update["follow_up_count"] == 1
        assert update["current_turn"] == 0
        assert update["current_topic"] == "Persistence"

        # route_progression should route to generate_question
        mock_next_state = dict(state)
        mock_next_state.update(update)
        next_step = route_progression(cast(InterviewState, mock_next_state))
        assert next_step == "generate_question"

    def test_adaptive_follow_up_question_targets_contradiction(self) -> None:
        # Construct an evaluation containing a contradiction
        disc = DiscrepancyReport(
            discrepancy_id="disc_1",
            claim_id="c1",
            claimed_assertion="The application uses an external Redis cluster.",
            actual_codebase_behavior="The checkpointer uses local SQLite.",
            severity=DiscrepancySeverity.CRITICAL,
            evidence_citations=[
                EvidenceCitation(
                    file_path="backend/app/interview/checkpointer.py",
                    start_line=25,
                    end_line=45,
                )
            ],
            explanation="Claimed Redis but code uses SQLite.",
        )
        contradicted_eval = EnhancedEvaluationResult(
            feedback="Contradicted",
            overall_score=3.0,
            technical_accuracy=3.0,
            codebase_grounding=0.0,
            reasoning_and_depth=4.0,
            correctness=False,
            should_follow_up=True,
            discrepancies=[disc],
        )

        state = create_initial_interview_state(
            interview_id="int_test_5",
            repo_id="owner/repo",
            max_turns=3,
            max_follow_ups=2,
        )
        state["follow_up_count"] = 1
        state["current_topic"] = "Persistence"
        state["turns"] = [
            {
                "turn_index": 0,
                "topic": "Persistence",
                "question": "What is the persistence layer?",
                "candidate_answer": "The application uses an external Redis cluster.",
                "evaluation": contradicted_eval.model_dump(),
                "is_follow_up": False,
            }
        ]

        q_update = node_generate_question(state, engine=MockInterviewEngine())

        assert q_update["status"] == "waiting_for_answer"
        generated_q_text = q_update["current_question"]
        # Adaptive probe should cite the contradicted assertion and file path
        assert "Redis" in generated_q_text
        assert "backend/app/interview/checkpointer.py" in generated_q_text

    def test_insufficient_evidence_does_not_count_as_contradiction(self) -> None:
        mock_retrieval = MagicMock(spec=RetrievalService)
        mock_retrieval.resolve_repo_id.return_value = "owner/repo"
        # Return SQLite checkpointer chunk which says nothing about Stripe
        mock_retrieval.search.return_value = SearchResponse(
            repo_id="owner/repo",
            query="",
            total_results=1,
            results=[_create_sample_chunk_result()],
        )

        pipeline = EvaluationPipeline(
            retrieval_service=mock_retrieval,
            evaluator=FactCheckingEvaluator(),
        )

        state = create_initial_interview_state(
            interview_id="int_test_6",
            repo_id="owner/repo",
            max_turns=3,
            max_follow_ups=2,
        )
        state["current_question"] = "How are webhooks handled?"
        state["latest_answer"] = (
            "We integrate with Stripe webhooks for customer subscription billing."
        )

        update = node_evaluate_answer(state, pipeline=pipeline)
        eval_data = update["latest_evaluation"]

        # Missing evidence is NOT a contradiction and must not trigger follow-up
        assert len(eval_data.get("discrepancies", [])) == 0
        verifs = eval_data.get("verifications", [])
        assert len(verifs) >= 1
        assert verifs[0]["verdict"] == ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE
        assert eval_data.get("should_follow_up") is False
        assert update["follow_up_count"] == 0
        assert update["current_turn"] == 1

    def test_follow_up_budget_exhaustion_advances_turn(self) -> None:
        # Simulate state where follow_up_count has reached max_follow_ups (2)
        state = create_initial_interview_state(
            interview_id="int_test_7",
            repo_id="owner/repo",
            max_turns=3,
            max_follow_ups=2,
        )
        state["current_turn"] = 0
        state["follow_up_count"] = 2  # At limit
        state["current_question"] = "Follow up question"
        state["latest_answer"] = "Another answer that could warrant follow up."

        # Even with an evaluator that sets should_follow_up=True
        mock_eval = MockEvaluator(scenario="contradicted")
        pipeline = EvaluationPipeline(
            retrieval_service=MagicMock(spec=RetrievalService),
            evaluator=mock_eval,
        )
        pipeline.evaluate_turn = MagicMock(  # type: ignore[method-assign]
            return_value=EnhancedEvaluationResult(
                feedback="Needs follow up",
                overall_score=4.0,
                technical_accuracy=4.0,
                codebase_grounding=4.0,
                reasoning_and_depth=4.0,
                should_follow_up=True,
            )
        )

        update = node_evaluate_answer(state, pipeline=pipeline)

        # Budget exhausted: must reset follow_up_count and increment turn
        assert update["follow_up_count"] == 0
        assert update["current_turn"] == 1

    def test_overall_question_budget_exhaustion_terminates_at_max_turns(self) -> None:
        state = create_initial_interview_state(
            interview_id="int_test_8",
            repo_id="owner/repo",
            max_turns=5,
            max_follow_ups=2,
        )
        state["current_turn"] = 5  # Reached max turns
        state["follow_up_count"] = 0

        next_step = route_progression(state)
        assert next_step == "finalize_report"


class TestGraphLifecycleAndCheckpointing:
    """Tests for compiled StateGraph execution with EvaluationPipeline and SQLite checkpointer."""

    def test_graph_pause_resume_with_fact_checking_pipeline(self) -> None:
        # Create an in-memory SQLite checkpointer
        import sqlite3

        conn = sqlite3.connect(":memory:", check_same_thread=False)
        checkpointer = SqliteSaver(conn)
        checkpointer.setup()

        mock_retrieval = MagicMock(spec=RetrievalService)
        mock_retrieval.resolve_repo_id.return_value = "owner/repo"
        mock_retrieval.search.return_value = SearchResponse(
            repo_id="owner/repo",
            query="",
            total_results=1,
            results=[_create_sample_chunk_result()],
        )

        pipeline = EvaluationPipeline(
            retrieval_service=mock_retrieval,
            evaluator=FactCheckingEvaluator(),
        )

        graph = build_interview_graph(
            retrieval_service=mock_retrieval,
            engine=MockInterviewEngine(),
            checkpointer=checkpointer,
            pipeline=pipeline,
        )

        thread_id = "thread_eval_test"
        config = make_thread_config(thread_id)

        initial_state = create_initial_interview_state(
            interview_id=thread_id,
            repo_id="owner/repo",
            max_turns=2,
        )

        # 1. Start graph -> runs until interrupt at await_answer
        graph.invoke(initial_state, config=config)

        snapshot_1 = graph.get_state(config)
        assert snapshot_1.values["status"] == "waiting_for_answer"
        assert snapshot_1.values["current_question"] is not None

        # 2. Resume with a candidate response
        from langgraph.types import Command

        answer = "The checkpointer uses SQLite in WAL mode for persistent checkpoints."
        graph.invoke(Command(resume=answer), config=config)

        # 3. Inspect resumed state
        snapshot_2 = graph.get_state(config)
        turns = snapshot_2.values.get("turns", [])
        assert len(turns) == 1
        turn_eval = turns[0]["evaluation"]
        assert turn_eval is not None
        assert turn_eval["overall_score"] >= 6.5

        # Verify API serialization compatibility
        resp = InterviewResponse.from_state(snapshot_2.values)
        assert resp.interview_id == thread_id
        assert len(resp.turns) == 1
        assert resp.turns[0].score == turn_eval["overall_score"]
        assert resp.latest_evaluation == turn_eval
        assert resp.turns[0].evaluation == turn_eval

        # Model dump roundtrip check
        dumped = resp.model_dump()
        reconstructed = InterviewResponse.model_validate(dumped)
        assert reconstructed.interview_id == resp.interview_id
