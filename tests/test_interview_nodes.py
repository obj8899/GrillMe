"""Comprehensive tests for interview engine, context retrieval, and state machine nodes."""

from unittest.mock import MagicMock

import pytest
from langgraph.types import Command

from backend.app.interview.checkpointer import make_thread_config, sqlite_checkpointer_context
from backend.app.interview.engine.mock import MockInterviewEngine
from backend.app.interview.engine.models import (
    AnswerEvaluationResult,
    ContextChunkRef,
    EvaluationRubric,
    GeneratedQuestion,
)
from backend.app.interview.exceptions import InvalidAnswerError
from backend.app.interview.graph import build_interview_graph
from backend.app.interview.nodes.context import node_retrieve_context
from backend.app.interview.nodes.progression import route_progression
from backend.app.interview.state import (
    InterviewTurn,
    create_initial_interview_state,
    now_iso,
)
from backend.app.rag.exceptions import RepositoryNotIndexedError
from backend.app.rag.models import QueryResult, SearchResponse


class TestMockInterviewEngine:
    """Verify deterministic mock engine behavior for questions, evaluations, and reports."""

    def setup_method(self) -> None:
        self.engine = MockInterviewEngine()

    def test_generate_question_with_grounded_context(self) -> None:
        """Question generator should incorporate symbol name and file path when chunks exist."""
        chunks = [
            ContextChunkRef(
                file_path="backend/app/core/config.py",
                start_line=10,
                end_line=50,
                symbol_name="Settings",
                content="class Settings(BaseSettings): ...",
                language="python",
                score=0.92,
            )
        ]
        q = self.engine.generate_question(
            repo_id="octocat/hello-world",
            topic="Configuration",
            turn_index=0,
            context_chunks=chunks,
            previous_questions=[],
        )

        assert isinstance(q, GeneratedQuestion)
        assert "Settings" in q.question_text
        assert "backend/app/core/config.py" in q.question_text
        assert "Settings" in q.rubric.key_points
        assert not q.is_follow_up

    def test_generate_question_fallback_when_context_empty(self) -> None:
        """When context is empty, question should fallback without fabricating details."""
        q = self.engine.generate_question(
            repo_id="octocat/hello-world",
            topic="Authentication",
            turn_index=0,
            context_chunks=[],
            previous_questions=[],
        )

        assert "Authentication" in q.question_text
        assert "octocat/hello-world" in q.question_text
        assert q.code_references == []
        assert "Authentication" in q.rubric.key_points

    def test_duplicate_question_prevention(self) -> None:
        """Engine should modify question focus if base question was already asked."""
        context = [
            ContextChunkRef(
                file_path="app/main.py",
                content="app = FastAPI()",
                language="python",
            )
        ]
        q1 = self.engine.generate_question(
            repo_id="owner/repo",
            topic="Architecture",
            turn_index=0,
            context_chunks=context,
            previous_questions=[],
        )

        q2 = self.engine.generate_question(
            repo_id="owner/repo",
            topic="Architecture",
            turn_index=1,
            context_chunks=context,
            previous_questions=[q1.question_text],
        )

        assert q1.question_text != q2.question_text
        assert "Focus:" in q2.question_text

    def test_generate_follow_up_question(self) -> None:
        """Follow-up questions should focus on error handling and edge cases."""
        q = self.engine.generate_question(
            repo_id="owner/repo",
            topic="Data Models",
            turn_index=0,
            context_chunks=[],
            previous_questions=[],
            is_follow_up=True,
            previous_answer="I defined models using Pydantic.",
        )

        assert q.is_follow_up
        assert "handle error recovery, edge cases" in q.question_text
        assert q.question_type == "follow_up"

    def test_evaluate_answer_empty_raises(self) -> None:
        """Submitting empty answer must raise InvalidAnswerError."""
        q = GeneratedQuestion(
            question_text="Explain settings.",
            topic="Config",
            rubric=EvaluationRubric(key_points=["Settings"]),
        )
        with pytest.raises(InvalidAnswerError):
            self.engine.evaluate_answer(
                question=q,
                candidate_answer="   ",
                context_chunks=[],
                turn_index=0,
                follow_up_count=0,
                max_follow_ups=1,
            )

    def test_evaluate_answer_scoring_dimensions(self) -> None:
        """Strong answer referencing key points should receive high scores across dimensions."""
        q = GeneratedQuestion(
            question_text="Explain settings.",
            topic="Config",
            rubric=EvaluationRubric(key_points=["Settings", "BaseSettings"]),
        )
        answer = (
            "We use the Settings class derived from BaseSettings because it centralizes "
            "environment variable loading, enforces validation, and decouples configuration."
        )
        eval_res = self.engine.evaluate_answer(
            question=q,
            candidate_answer=answer,
            context_chunks=[],
            turn_index=0,
            follow_up_count=0,
            max_follow_ups=1,
        )

        assert isinstance(eval_res, AnswerEvaluationResult)
        assert eval_res.technical_accuracy >= 8.0
        assert eval_res.codebase_grounding >= 8.0
        assert eval_res.reasoning_and_depth >= 8.0
        assert eval_res.overall_score >= 8.0
        assert eval_res.correctness is True
        assert eval_res.should_follow_up is False

    def test_evaluate_answer_triggers_follow_up_when_shallow(self) -> None:
        """Shallow answer should trigger a follow-up if under max_follow_ups."""
        q = GeneratedQuestion(
            question_text="Explain architecture.",
            topic="Core",
            rubric=EvaluationRubric(key_points=["Router", "Dependency"]),
        )
        # Shallow answer without key points
        eval_res = self.engine.evaluate_answer(
            question=q,
            candidate_answer="It's just Python code.",
            context_chunks=[],
            turn_index=0,
            follow_up_count=0,
            max_follow_ups=1,
        )

        assert eval_res.overall_score < 6.0
        assert eval_res.should_follow_up is True

        # When already at max_follow_ups, should_follow_up must be False
        eval_res_capped = self.engine.evaluate_answer(
            question=q,
            candidate_answer="It's just Python code.",
            context_chunks=[],
            turn_index=0,
            follow_up_count=1,
            max_follow_ups=1,
        )
        assert eval_res_capped.should_follow_up is False

    def test_generate_report(self) -> None:
        """Synthesized final report should compute mean score and partition weak/strong topics."""
        turns: list[InterviewTurn] = [
            {
                "turn_index": 0,
                "topic": "Architecture",
                "context_chunks": [],
                "question": "Q1",
                "rubric": {},
                "candidate_answer": "A1",
                "evaluation": {"overall_turn_score": 9.0},
                "is_follow_up": False,
                "follow_up_for_turn": None,
                "created_at": now_iso(),
                "answered_at": now_iso(),
            },
            {
                "turn_index": 1,
                "topic": "Error Handling",
                "context_chunks": [],
                "question": "Q2",
                "rubric": {},
                "candidate_answer": "A2",
                "evaluation": {"overall_turn_score": 5.0},
                "is_follow_up": False,
                "follow_up_for_turn": None,
                "created_at": now_iso(),
                "answered_at": now_iso(),
            },
        ]

        report = self.engine.generate_report(
            interview_id="sess-rep-1",
            repo_id="test/repo",
            turns=turns,
        )

        assert report.interview_id == "sess-rep-1"
        assert report.total_turns == 2
        assert report.average_score == 7.0
        assert "Architecture" in report.strong_topics
        assert "Error Handling" in report.weak_topics
        assert len(report.recommendations) > 0


class TestContextRetrievalNode:
    """Verify repository-scoped context retrieval and graceful fallback handling."""

    def test_retrieve_context_with_service(self) -> None:
        """Context retrieval should invoke RetrievalService with canonical repo_id."""
        mock_retrieval = MagicMock()
        mock_retrieval.search.return_value = SearchResponse(
            repo_id="owner/repo",
            query="Core Architecture & Module Boundaries architecture implementation",
            total_results=1,
            results=[
                QueryResult(
                    chunk_id="chunk-123",
                    repo_id="owner/repo",
                    file_path="src/engine.py",
                    language="python",
                    chunk_type="class",
                    symbol_name="Engine",
                    start_line=10,
                    end_line=30,
                    content="class Engine: pass",
                    distance=0.15,
                    score=0.85,
                )
            ],
        )

        state = create_initial_interview_state("int-1", "owner/repo")
        result = node_retrieve_context(state, retrieval_service=mock_retrieval)

        assert result["status"] == "in_progress"
        assert len(result["current_context"]) == 1
        assert result["current_context"][0]["file_path"] == "src/engine.py"
        assert result["current_context"][0]["symbol_name"] == "Engine"
        assert result["current_context"][0]["score"] == 0.85

    def test_retrieve_context_not_indexed_fallback(self) -> None:
        """If repository is not indexed, context should safely return empty list without error."""
        mock_retrieval = MagicMock()
        mock_retrieval.search.side_effect = RepositoryNotIndexedError("unindexed/repo")

        state = create_initial_interview_state("int-2", "unindexed/repo")
        result = node_retrieve_context(state, retrieval_service=mock_retrieval)

        assert result["status"] == "in_progress"
        assert result["current_context"] == []

    def test_retrieve_context_repository_isolation(self) -> None:
        """Search query must be strictly scoped to the interview's repository ID."""
        mock_retrieval = MagicMock()
        mock_retrieval.search.return_value = SearchResponse(
            repo_id="alpha/repo-a",
            query="test",
            total_results=0,
            results=[],
        )

        state = create_initial_interview_state("int-iso", "alpha/repo-a")
        node_retrieve_context(state, retrieval_service=mock_retrieval)

        # Inspect call args to ensure repo_id passed to SearchRequest was 'alpha/repo-a'
        search_call_args = mock_retrieval.search.call_args[0][0]
        assert search_call_args.repo_id == "alpha/repo-a"


class TestProgressionRouter:
    """Verify conditional edge routing rules."""

    def test_route_progression_follow_up(self) -> None:
        """When follow_up_count > 0, router must return 'generate_question'."""
        state = create_initial_interview_state("int-p1", "owner/repo", max_turns=3)
        state["follow_up_count"] = 1
        assert route_progression(state) == "generate_question"

    def test_route_progression_next_turn(self) -> None:
        """When follow_up_count == 0 and turns remain, router must return 'retrieve_context'."""
        state = create_initial_interview_state("int-p2", "owner/repo", max_turns=3)
        state["current_turn"] = 1
        state["follow_up_count"] = 0
        assert route_progression(state) == "retrieve_context"

    def test_route_progression_finalize(self) -> None:
        """When current_turn >= max_turns, router must return 'finalize_report'."""
        state = create_initial_interview_state("int-p3", "owner/repo", max_turns=2)
        state["current_turn"] = 2
        state["follow_up_count"] = 0
        assert route_progression(state) == "finalize_report"


class TestGraphInterruptAndProgressionIntegration:
    """Verify end-to-end multi-turn, follow-up, and interrupt/resume execution in LangGraph."""

    def test_graph_follow_up_execution_and_enforcement(self) -> None:
        """Follow-up question should be triggered on shallow answer and capped at max_follow_ups."""
        with sqlite_checkpointer_context(":memory:") as checkpointer:
            graph = build_interview_graph(checkpointer=checkpointer)
            interview_id = "test-fu-flow"
            config = make_thread_config(interview_id)

            # 1 main turn, max 1 follow-up
            init_state = create_initial_interview_state(
                interview_id=interview_id,
                repo_id="test/repo",
                max_turns=1,
                max_follow_ups=1,
            )

            # Step 1: Start interview -> prompts Q1 (Turn 0)
            res_1 = graph.invoke(init_state, config=config)
            interrupt_1 = res_1.get("__interrupt__", ())[0].value
            assert interrupt_1["is_follow_up"] is False
            assert interrupt_1["turn_index"] == 0

            # Step 2: Candidate gives shallow answer -> evaluator sets should_follow_up=True
            res_2 = graph.invoke(Command(resume="Short brief answer."), config=config)
            interrupt_2 = res_2.get("__interrupt__", ())[0].value

            # Follow-up question generated for the same turn!
            assert interrupt_2["is_follow_up"] is True
            assert interrupt_2["turn_index"] == 0

            # Step 3: Candidate answers follow-up -> max_follow_ups reached -> interview finishes
            res_3 = graph.invoke(
                Command(resume="Detailed explanation of error handling and recovery strategies."),
                config=config,
            )
            assert res_3["status"] == "completed"
            assert len(res_3["turns"]) == 2
            assert res_3["turns"][0]["is_follow_up"] is False
            assert res_3["turns"][1]["is_follow_up"] is True
            assert res_3["summary_report"] is not None

    def test_await_answer_rejects_empty_answer_on_resume(self) -> None:
        """Submitting empty string on resume must raise InvalidAnswerError."""
        with sqlite_checkpointer_context(":memory:") as checkpointer:
            graph = build_interview_graph(checkpointer=checkpointer)
            config = make_thread_config("empty-ans-test")
            init_state = create_initial_interview_state("empty-ans-test", "test/repo")

            graph.invoke(init_state, config=config)

            with pytest.raises(InvalidAnswerError, match="cannot be empty"):
                graph.invoke(Command(resume="   "), config=config)

    def test_no_repeated_evaluation_or_regeneration_during_resume(self) -> None:
        """Resuming graph must evaluate answer once without regenerating the question."""
        with sqlite_checkpointer_context(":memory:") as checkpointer:
            graph = build_interview_graph(checkpointer=checkpointer)
            config = make_thread_config("no-repeat-test")
            init_state = create_initial_interview_state(
                "no-repeat-test", "test/repo", max_turns=1, max_follow_ups=0
            )

            # Initial run generates question Q
            res_1 = graph.invoke(init_state, config=config)
            initial_question = res_1.get("__interrupt__", ())[0].value["question"]

            # Snapshot prior to resume
            snap_before = graph.get_state(config)
            assert snap_before.values["current_question"] == initial_question

            # Resume with candidate answer
            res_2 = graph.invoke(
                Command(resume="Solid answer discussing module boundaries and trade-offs."),
                config=config,
            )

            # Turn history must contain exactly 1 turn recording the initial question
            assert len(res_2["turns"]) == 1
            assert res_2["turns"][0]["question"] == initial_question
            assert res_2["status"] == "completed"
