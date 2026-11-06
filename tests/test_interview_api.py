"""Integration tests for GrillMe FastAPI interview endpoints (/api/interviews/*)."""

from collections.abc import Generator
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from backend.app.interview.checkpointer import SQLiteCheckpointerManager
from backend.app.interview.dependencies import (
    get_checkpointer_manager,
    get_interview_engine,
)
from backend.app.interview.engine.mock import MockInterviewEngine
from backend.app.main import app
from backend.app.rag.dependencies import get_embedding_provider, get_vector_store
from backend.app.rag.embeddings.mock import MockEmbeddingProvider
from backend.app.rag.vector_store.base import VectorRecord
from backend.app.rag.vector_store.chroma_store import ChromaVectorStore


@pytest.fixture
def interview_client(tmp_path: Path) -> Generator[TestClient, None, None]:
    """Configure TestClient with isolated temporary Chroma store and SQLite checkpointer."""
    test_chroma = ChromaVectorStore(
        persist_directory=str(tmp_path / "test_api_chroma"),
        collection_name="test_api_interview_collection",
    )
    test_embedder = MockEmbeddingProvider()

    # Pre-populate index for 'sample/repo'
    sample_doc = "def process_pipeline(): return True"
    test_chroma.upsert(
        [
            VectorRecord(
                id="sample/repo:engine.py:function:process_pipeline:1:hash123",
                embedding=test_embedder.embed_text(sample_doc),
                document=sample_doc,
                metadata={
                    "repo_id": "sample/repo",
                    "file_path": "engine.py",
                    "language": "python",
                    "chunk_type": "function",
                    "symbol_name": "process_pipeline",
                    "start_line": 1,
                    "end_line": 5,
                },
            )
        ]
    )

    checkpointer_db = tmp_path / "test_api_checkpoints.sqlite"
    test_checkpointer_mgr = SQLiteCheckpointerManager(db_path=checkpointer_db)
    test_engine = MockInterviewEngine()

    app.dependency_overrides[get_vector_store] = lambda: test_chroma
    app.dependency_overrides[get_embedding_provider] = lambda: test_embedder
    app.dependency_overrides[get_checkpointer_manager] = lambda: test_checkpointer_mgr
    app.dependency_overrides[get_interview_engine] = lambda: test_engine

    with TestClient(app) as client:
        yield client

    test_checkpointer_mgr.close()
    app.dependency_overrides.clear()


def test_create_interview_success(interview_client: TestClient) -> None:
    """Create an interview for an indexed repository and verify the initial question."""
    response = interview_client.post(
        "/api/interviews",
        json={
            "repo_id": "sample/repo",
            "max_turns": 2,
            "max_follow_ups": 0,
            "candidate_id": "candidate_1",
            "initial_topic": "Pipeline Processing",
        },
    )
    assert response.status_code == 201
    data = response.json()
    assert data["interview_id"].startswith("int_")
    assert data["repo_id"] == "sample/repo"
    assert data["status"] == "waiting_for_answer"
    assert data["current_turn"] == 0
    assert data["max_turns"] == 2
    assert data["total_turns"] == 2
    assert data["current_question"] is not None
    assert "process_pipeline" in data["current_question"] or "engine.py" in data["current_question"]


def test_create_interview_repository_not_indexed(interview_client: TestClient) -> None:
    """Attempting to create an interview on an unindexed repository returns 400 Bad Request."""
    response = interview_client.post(
        "/api/interviews",
        json={"repo_id": "unindexed/repo", "max_turns": 2},
    )
    assert response.status_code == 400
    assert "has not been indexed yet" in response.json()["detail"]


def test_create_interview_validation_error(interview_client: TestClient) -> None:
    """Omitting repository identifier fails with 422 Unprocessable Entity."""
    response = interview_client.post("/api/interviews", json={"max_turns": 3})
    assert response.status_code == 422


def test_get_interview_state(interview_client: TestClient) -> None:
    """Fetch current state and question for an existing interview."""
    create_res = interview_client.post(
        "/api/interviews",
        json={"repo_id": "sample/repo", "max_turns": 1, "max_follow_ups": 0},
    )
    interview_id = create_res.json()["interview_id"]

    get_res = interview_client.get(f"/api/interviews/{interview_id}")
    assert get_res.status_code == 200
    data = get_res.json()
    assert data["interview_id"] == interview_id
    assert data["status"] == "waiting_for_answer"
    assert data["current_question"] is not None
    assert data["turns"] == []


def test_get_interview_not_found(interview_client: TestClient) -> None:
    """Querying an unknown interview ID returns 404 Not Found."""
    response = interview_client.get("/api/interviews/int_non_existent")
    assert response.status_code == 404
    assert "was not found" in response.json()["detail"]


def test_submit_answer_advances_and_completes(interview_client: TestClient) -> None:
    """Submit answer to a 1-turn interview and verify transition to completed with final report."""
    create_res = interview_client.post(
        "/api/interviews",
        json={"repo_id": "sample/repo", "max_turns": 1, "max_follow_ups": 0},
    )
    interview_id = create_res.json()["interview_id"]

    answer_res = interview_client.post(
        f"/api/interviews/{interview_id}/answer",
        json={
            "answer": (
                "The process_pipeline function in engine.py coordinates input validation, "
                "data transformation, and error recovery using clear module boundaries."
            )
        },
    )
    assert answer_res.status_code == 200
    data = answer_res.json()
    assert data["status"] == "completed"
    assert data["overall_score"] is not None
    assert data["final_report"] is not None
    assert len(data["turns"]) == 1
    assert data["turns"][0]["score"] is not None


def test_submit_answer_empty_rejected(interview_client: TestClient) -> None:
    """Submitting empty answer returns 400 Bad Request."""
    create_res = interview_client.post(
        "/api/interviews",
        json={"repo_id": "sample/repo", "max_turns": 1},
    )
    interview_id = create_res.json()["interview_id"]

    response = interview_client.post(
        f"/api/interviews/{interview_id}/answer",
        json={"answer": "   "},
    )
    assert response.status_code == 400
    assert "cannot be empty" in response.json()["detail"]


def test_submit_answer_to_completed_interview_rejected(interview_client: TestClient) -> None:
    """Submitting answer to an already completed interview returns 409 Conflict."""
    create_res = interview_client.post(
        "/api/interviews",
        json={"repo_id": "sample/repo", "max_turns": 1, "max_follow_ups": 0},
    )
    interview_id = create_res.json()["interview_id"]

    # Answer turn 1 -> completes interview
    interview_client.post(
        f"/api/interviews/{interview_id}/answer",
        json={"answer": "Solid architectural explanation of engine.py and process_pipeline."},
    )

    # Attempt second answer submission
    second_res = interview_client.post(
        f"/api/interviews/{interview_id}/answer",
        json={"answer": "Attempting extra answer on completed session."},
    )
    assert second_res.status_code == 409
    assert "already been completed" in second_res.json()["detail"]


def test_cancel_interview_and_prevent_further_answers(interview_client: TestClient) -> None:
    """Cancelling an interview updates status and blocks subsequent answer submissions."""
    create_res = interview_client.post(
        "/api/interviews",
        json={"repo_id": "sample/repo", "max_turns": 2},
    )
    interview_id = create_res.json()["interview_id"]

    # Cancel interview
    cancel_res = interview_client.post(f"/api/interviews/{interview_id}/cancel")
    assert cancel_res.status_code == 200
    assert cancel_res.json()["status"] == "cancelled"

    # Repeated cancellation is idempotent
    repeat_cancel = interview_client.post(f"/api/interviews/{interview_id}/cancel")
    assert repeat_cancel.status_code == 200
    assert repeat_cancel.json()["status"] == "cancelled"

    # Answer submission to cancelled interview fails with 409 Conflict
    answer_res = interview_client.post(
        f"/api/interviews/{interview_id}/answer",
        json={"answer": "Trying to answer a cancelled interview."},
    )
    assert answer_res.status_code == 409
    assert "cancelled" in answer_res.json()["detail"]


def test_cancel_completed_interview_rejected(interview_client: TestClient) -> None:
    """Cancelling an already completed interview returns 409 Conflict."""
    create_res = interview_client.post(
        "/api/interviews",
        json={"repo_id": "sample/repo", "max_turns": 1, "max_follow_ups": 0},
    )
    interview_id = create_res.json()["interview_id"]

    interview_client.post(
        f"/api/interviews/{interview_id}/answer",
        json={"answer": "Complete answer covering process_pipeline."},
    )

    cancel_res = interview_client.post(f"/api/interviews/{interview_id}/cancel")
    assert cancel_res.status_code == 409
    assert "already been completed" in cancel_res.json()["detail"]


def test_resume_endpoint_inspects_active_state(interview_client: TestClient) -> None:
    """Resume endpoint safely fetches active state for a reconnecting candidate."""
    create_res = interview_client.post(
        "/api/interviews",
        json={"repo_id": "sample/repo", "max_turns": 2},
    )
    interview_id = create_res.json()["interview_id"]

    resume_res = interview_client.post(f"/api/interviews/{interview_id}/resume")
    assert resume_res.status_code == 200
    assert resume_res.json()["interview_id"] == interview_id
    assert resume_res.json()["status"] == "waiting_for_answer"


def test_interview_state_isolation(interview_client: TestClient) -> None:
    """Ensure two separate interviews do not share or collide state."""
    res_a = interview_client.post(
        "/api/interviews", json={"repo_id": "sample/repo", "max_turns": 2, "max_follow_ups": 0}
    )
    res_b = interview_client.post(
        "/api/interviews", json={"repo_id": "sample/repo", "max_turns": 3, "max_follow_ups": 0}
    )
    id_a = res_a.json()["interview_id"]
    id_b = res_b.json()["interview_id"]

    # Answer Interview A only
    interview_client.post(
        f"/api/interviews/{id_a}/answer",
        json={"answer": "Candidate A response on engine.py architecture."},
    )

    state_a = interview_client.get(f"/api/interviews/{id_a}").json()
    state_b = interview_client.get(f"/api/interviews/{id_b}").json()

    assert len(state_a["turns"]) == 1
    assert state_a["current_turn"] == 1

    # Interview B remains untouched at turn 0 with 0 recorded turns
    assert len(state_b["turns"]) == 0
    assert state_b["current_turn"] == 0
    assert state_b["status"] == "waiting_for_answer"


def test_graph_recovery_across_simulated_process_restart(tmp_path: Path) -> None:
    """Verify an interview session can be recovered and resumed after server restart."""
    test_chroma = ChromaVectorStore(
        persist_directory=str(tmp_path / "persist_chroma"),
        collection_name="persist_interview_collection",
    )
    test_embedder = MockEmbeddingProvider()
    test_chroma.upsert(
        [
            VectorRecord(
                id="sample/repo:app.py:func:start:1:hash999",
                embedding=test_embedder.embed_text("def start(): pass"),
                document="def start(): pass",
                metadata={"repo_id": "sample/repo", "file_path": "app.py"},
            )
        ]
    )

    db_file = tmp_path / "reconstructed_checkpoints.sqlite"

    # --- Session 1: Create interview and start ---
    mgr_1 = SQLiteCheckpointerManager(db_path=db_file)
    app.dependency_overrides[get_vector_store] = lambda: test_chroma
    app.dependency_overrides[get_embedding_provider] = lambda: test_embedder
    app.dependency_overrides[get_checkpointer_manager] = lambda: mgr_1
    app.dependency_overrides[get_interview_engine] = MockInterviewEngine

    with TestClient(app) as client_1:
        create_res = client_1.post(
            "/api/interviews",
            json={"repo_id": "sample/repo", "max_turns": 2, "max_follow_ups": 0},
        )
        interview_id = create_res.json()["interview_id"]
        original_q = create_res.json()["current_question"]

    mgr_1.close()
    app.dependency_overrides.clear()

    # --- Session 2: New manager and client pointing to the same SQLite file ---
    mgr_2 = SQLiteCheckpointerManager(db_path=db_file)
    app.dependency_overrides[get_vector_store] = lambda: test_chroma
    app.dependency_overrides[get_embedding_provider] = lambda: test_embedder
    app.dependency_overrides[get_checkpointer_manager] = lambda: mgr_2
    app.dependency_overrides[get_interview_engine] = MockInterviewEngine

    with TestClient(app) as client_2:
        # Recover state: original question must be preserved
        get_res = client_2.get(f"/api/interviews/{interview_id}")
        assert get_res.status_code == 200
        assert get_res.json()["current_question"] == original_q

        # Answer question 1
        answer_res = client_2.post(
            f"/api/interviews/{interview_id}/answer",
            json={"answer": "Recovered process answer explaining app.py."},
        )
        assert answer_res.status_code == 200
        assert len(answer_res.json()["turns"]) == 1

    mgr_2.close()
    app.dependency_overrides.clear()
