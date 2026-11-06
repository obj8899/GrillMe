"""Tests for InterviewState, SQLite checkpointer, and LangGraph state machine skeleton."""

import tempfile
from pathlib import Path

import pytest
from langgraph.types import Command

from backend.app.interview.checkpointer import (
    SQLiteCheckpointerManager,
    make_thread_config,
    sqlite_checkpointer_context,
)
from backend.app.interview.exceptions import CheckpointerError
from backend.app.interview.graph import build_interview_graph
from backend.app.interview.models import (
    AnswerRequest,
    CreateInterviewRequest,
    InterviewResponse,
)
from backend.app.interview.state import (
    create_initial_interview_state,
    now_iso,
)


class TestInterviewStateAndModels:
    """Validate TypedDict state construction and Pydantic API schemas."""

    def test_create_initial_interview_state(self) -> None:
        """Verify default state initialization contains all expected fields and formats."""
        state = create_initial_interview_state(
            interview_id="test-session-123",
            repo_id="octocat/Hello-World",
            max_turns=3,
            max_follow_ups=1,
            candidate_id="user_42",
            initial_topic="Authentication",
        )

        assert state["interview_id"] == "test-session-123"
        assert state["repo_id"] == "octocat/hello-world"
        assert state["candidate_id"] == "user_42"
        assert state["status"] == "created"
        assert state["current_turn"] == 0
        assert state["max_turns"] == 3
        assert state["max_follow_ups"] == 1
        assert state["current_topic"] == "Authentication"
        assert state["follow_up_count"] == 0
        assert state["current_context"] == []
        assert state["current_question"] is None
        assert state["latest_answer"] is None
        assert state["turns"] == []
        assert state["overall_score"] is None
        assert state["created_at"] is not None
        assert state["updated_at"] is not None

    def test_create_interview_request_validation(self) -> None:
        """Ensure CreateInterviewRequest enforces repository identifier presence and bounds."""
        req = CreateInterviewRequest(repo_id="owner/repo", max_turns=5)
        assert req.repo_id == "owner/repo"
        assert req.max_turns == 5

        url_req = CreateInterviewRequest(repo_url="https://github.com/owner/repo")
        assert url_req.repo_url == "https://github.com/owner/repo"

        # Missing both repo_id and repo_url must raise ValueError
        with pytest.raises(ValueError, match="Either 'repo_id' or 'repo_url' must be provided"):
            CreateInterviewRequest(repo_id=None, repo_url=None)

        # Invalid turn counts must fail validation
        with pytest.raises(ValueError):
            CreateInterviewRequest(repo_id="owner/repo", max_turns=0)

        with pytest.raises(ValueError):
            CreateInterviewRequest(repo_id="owner/repo", max_turns=25)

    def test_answer_request_validation(self) -> None:
        """Ensure AnswerRequest enforces non-empty content."""
        req = AnswerRequest(answer="I used dependency injection to decouple components.")
        assert "dependency injection" in req.answer

        with pytest.raises(ValueError):
            AnswerRequest(answer="")

    def test_interview_response_from_state(self) -> None:
        """Verify transformation of state dictionary to API response schema."""
        state = create_initial_interview_state(
            interview_id="sess-99",
            repo_id="owner/repo",
            max_turns=2,
        )
        state["status"] = "in_progress"
        state["current_question"] = "How does caching work?"
        state["turns"] = [
            {
                "turn_index": 0,
                "topic": "Caching",
                "context_chunks": [],
                "question": "How does caching work?",
                "rubric": {},
                "candidate_answer": "In-memory LRU cache.",
                "evaluation": {
                    "overall_turn_score": 9.0,
                    "feedback": "Great concise explanation.",
                },
                "is_follow_up": False,
                "follow_up_for_turn": None,
                "created_at": now_iso(),
                "answered_at": now_iso(),
            }
        ]
        state["overall_score"] = 9.0

        response = InterviewResponse.from_state(state)
        assert response.interview_id == "sess-99"
        assert response.repo_id == "owner/repo"
        assert response.status == "in_progress"
        assert response.current_question == "How does caching work?"
        assert len(response.turns) == 1
        assert response.turns[0].score == 9.0
        assert response.turns[0].candidate_answer == "In-memory LRU cache."
        assert response.overall_score == 9.0


class TestCheckpointerLifecycle:
    """Validate SQLite checkpointer initialization, context manager, and thread config."""

    def test_make_thread_config(self) -> None:
        """Ensure thread config formatting and error handling."""
        config = make_thread_config("interview-uuid-1")
        assert config == {"configurable": {"thread_id": "interview-uuid-1"}}

        with pytest.raises(CheckpointerError, match="cannot be empty"):
            make_thread_config("")

    def test_sqlite_checkpointer_context(self) -> None:
        """Verify context manager initializes tables and releases connection."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            db_path = Path(tmpdir) / "test_checkpoints.sqlite"
            with sqlite_checkpointer_context(db_path) as saver:
                assert saver is not None
                # Check tables exist in the database
                cur = saver.conn.cursor()
                query = "SELECT name FROM sqlite_master WHERE type='table';"
                tables = [r[0] for r in cur.execute(query)]
                assert "checkpoints" in tables
                assert "writes" in tables

    def test_sqlite_checkpointer_manager(self) -> None:
        """Verify SQLiteCheckpointerManager lifecycle and reuse."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            db_path = Path(tmpdir) / "mgr_checkpoints.sqlite"
            manager = SQLiteCheckpointerManager(db_path)
            saver1 = manager.get_saver()
            saver2 = manager.get_saver()
            assert saver1 is saver2  # Reuses same initialized instance
            manager.close()
            assert manager._conn is None


class TestInterviewGraphWorkflow:
    """Validate LangGraph interview execution, human-in-the-loop pause/resume, and persistence."""

    def test_graph_interrupt_and_resume_in_memory(self) -> None:
        """Verify single-turn interrupt, candidate response resume, and completion in memory."""
        with sqlite_checkpointer_context(":memory:") as checkpointer:
            graph = build_interview_graph(checkpointer=checkpointer)
            interview_id = "test-mem-1"
            config = make_thread_config(interview_id)

            initial_state = create_initial_interview_state(
                interview_id=interview_id,
                repo_id="test/repo",
                max_turns=1,
                max_follow_ups=0,
            )

            # Step 1: Initial invocation advances to await_answer and interrupts
            result_1 = graph.invoke(initial_state, config=config)
            interrupts = result_1.get("__interrupt__", ())
            assert len(interrupts) > 0
            assert interrupts[0].value["type"] == "await_answer"
            assert interrupts[0].value["interview_id"] == interview_id

            # Verify snapshot state
            snapshot = graph.get_state(config)
            assert snapshot.next == ("await_answer",)
            assert snapshot.values["status"] == "waiting_for_answer"
            assert snapshot.values["current_question"] is not None

            # Step 2: Resume with candidate answer
            result_2 = graph.invoke(
                Command(resume="We used modular packaging and AST parsing."),
                config=config,
            )

            # Turn complete: status should transition to completed (max_turns=1)
            assert result_2["status"] == "completed"
            assert len(result_2["turns"]) == 1
            expected_ans = "We used modular packaging and AST parsing."
            assert result_2["turns"][0]["candidate_answer"] == expected_ans
            assert result_2["overall_score"] is not None

            # Verify terminal state
            final_snapshot = graph.get_state(config)
            assert final_snapshot.next == ()
            assert final_snapshot.values["status"] == "completed"

    def test_persistence_across_graph_reconstruction(self) -> None:
        """Verify state is preserved after reconstructing graph from disk SQLite DB."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            db_path = Path(tmpdir) / "persistent_interview.sqlite"
            interview_id = "reconstructed-session-1"
            config = make_thread_config(interview_id)

            # --- Session 1: Run until interrupt and close checkpointer ---
            with sqlite_checkpointer_context(db_path) as saver_1:
                graph_1 = build_interview_graph(checkpointer=saver_1)
                init_state = create_initial_interview_state(
                    interview_id=interview_id,
                    repo_id="fastapi/fastapi",
                    max_turns=2,
                    max_follow_ups=0,
                )
                res_1 = graph_1.invoke(init_state, config=config)
                assert len(res_1.get("__interrupt__", ())) > 0

            # --- Session 2: Open brand-new checkpointer & graph on the same DB file ---
            with sqlite_checkpointer_context(db_path) as saver_2:
                graph_2 = build_interview_graph(checkpointer=saver_2)

                # Check state is successfully reloaded from SQLite
                reloaded_snapshot = graph_2.get_state(config)
                assert reloaded_snapshot.values["interview_id"] == interview_id
                assert reloaded_snapshot.values["status"] == "waiting_for_answer"
                assert reloaded_snapshot.next == ("await_answer",)

                # Resume the reloaded graph with candidate answer 1
                res_2 = graph_2.invoke(
                    Command(resume="FastAPI uses Starlette and Pydantic under the hood."),
                    config=config,
                )

                # Since max_turns=2, it proceeds to turn 1 question and interrupts again!
                interrupts_turn_2 = res_2.get("__interrupt__", ())
                assert len(interrupts_turn_2) > 0
                assert interrupts_turn_2[0].value["turn_index"] == 1

            # --- Session 3: Open third graph instance to answer turn 2 ---
            with sqlite_checkpointer_context(db_path) as saver_3:
                graph_3 = build_interview_graph(checkpointer=saver_3)
                res_3 = graph_3.invoke(
                    Command(resume="Dependency injection manages service lifecycles cleanly."),
                    config=config,
                )
                assert res_3["status"] == "completed"
                assert len(res_3["turns"]) == 2
                assert res_3["turns"][0]["turn_index"] == 0
                assert res_3["turns"][1]["turn_index"] == 1

    def test_interview_thread_isolation(self) -> None:
        """Verify distinct interview IDs do not leak or collide state within the same database."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            db_path = Path(tmpdir) / "multi_interview.sqlite"
            with sqlite_checkpointer_context(db_path) as saver:
                graph = build_interview_graph(checkpointer=saver)

                id_a = "interview-tenant-alpha"
                id_b = "interview-tenant-bravo"
                cfg_a = make_thread_config(id_a)
                cfg_b = make_thread_config(id_b)

                # Initialize interview A
                graph.invoke(
                    create_initial_interview_state(id_a, repo_id="repo/alpha", max_turns=2),
                    config=cfg_a,
                )

                # Initialize interview B
                graph.invoke(
                    create_initial_interview_state(id_b, repo_id="repo/bravo", max_turns=3),
                    config=cfg_b,
                )

                # Inspect snapshots
                snap_a = graph.get_state(cfg_a)
                snap_b = graph.get_state(cfg_b)

                assert snap_a.values["interview_id"] == id_a
                assert snap_a.values["repo_id"] == "repo/alpha"
                assert snap_a.values["max_turns"] == 2

                assert snap_b.values["interview_id"] == id_b
                assert snap_b.values["repo_id"] == "repo/bravo"
                assert snap_b.values["max_turns"] == 3

                # Answer Interview A only
                graph.invoke(Command(resume="Answer from candidate A"), config=cfg_a)

                # Verify A updated, but B remained untouched
                snap_a_updated = graph.get_state(cfg_a)
                snap_b_untouched = graph.get_state(cfg_b)

                assert len(snap_a_updated.values["turns"]) == 1
                expected_turn_ans = "Answer from candidate A"
                assert snap_a_updated.values["turns"][0]["candidate_answer"] == expected_turn_ans

                assert len(snap_b_untouched.values["turns"]) == 0
                assert snap_b_untouched.values["current_turn"] == 0

    def test_uninitialized_thread_returns_empty_state(self) -> None:
        """Verify querying an unknown thread_id returns empty state snapshot."""
        with sqlite_checkpointer_context(":memory:") as saver:
            graph = build_interview_graph(checkpointer=saver)
            unknown_cfg = make_thread_config("non-existent-interview-id")
            snap = graph.get_state(unknown_cfg)
            assert snap.values == {}
            assert snap.next == ()
