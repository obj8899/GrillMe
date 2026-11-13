"""Integration tests for the post-interview report retrieval endpoint.

Tests GET /api/interviews/{interview_id}/report for JSON and Markdown formats.
"""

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
def api_client(tmp_path: Path) -> Generator[TestClient, None, None]:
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

    test_cp = SQLiteCheckpointerManager(db_path=str(tmp_path / "test_api_checkpoints.sqlite"))
    mock_engine = MockInterviewEngine()

    app.dependency_overrides[get_vector_store] = lambda: test_chroma
    app.dependency_overrides[get_embedding_provider] = lambda: test_embedder
    app.dependency_overrides[get_checkpointer_manager] = lambda: test_cp
    app.dependency_overrides[get_interview_engine] = lambda: mock_engine

    with TestClient(app) as client:
        yield client

    app.dependency_overrides.clear()


def _complete_one_turn_interview(client: TestClient) -> str:
    """Helper to create and complete a 1-turn interview, returning interview_id."""
    create_res = client.post(
        "/api/interviews",
        json={"repo_id": "sample/repo", "max_turns": 1},
    )
    assert create_res.status_code == 201
    interview_id = create_res.json()["interview_id"]

    answer_res = client.post(
        f"/api/interviews/{interview_id}/answer",
        json={
            "answer": (
                "The process_pipeline function in engine.py coordinates input validation, "
                "data transformation, and error recovery using clear module boundaries."
            )
        },
    )
    assert answer_res.status_code == 200
    assert answer_res.json()["status"] == "completed"
    return str(interview_id)


class TestReportRetrievalAPI:
    """Tests for GET /api/interviews/{interview_id}/report."""

    def test_get_report_json_default(self, api_client: TestClient) -> None:
        interview_id = _complete_one_turn_interview(api_client)

        res = api_client.get(f"/api/interviews/{interview_id}/report")
        assert res.status_code == 200
        data = res.json()

        assert data["interview_id"] == interview_id
        assert data["repo_id"] == "sample/repo"
        assert data["total_turns"] == 1
        assert "overall_score" in data
        assert "performance_band" in data
        assert "executive_summary" in data
        assert "dimensional_breakdown" in data
        assert len(data["dimensional_breakdown"]) == 4
        assert "topic_breakdowns" in data
        assert "turn_scorecards" in data
        assert len(data["turn_scorecards"]) == 1

    def test_get_report_json_explicit_format(self, api_client: TestClient) -> None:
        interview_id = _complete_one_turn_interview(api_client)

        res = api_client.get(f"/api/interviews/{interview_id}/report?format=json")
        assert res.status_code == 200
        assert res.headers["content-type"].startswith("application/json")
        data = res.json()
        assert data["interview_id"] == interview_id

    def test_get_report_markdown_format(self, api_client: TestClient) -> None:
        interview_id = _complete_one_turn_interview(api_client)

        res = api_client.get(f"/api/interviews/{interview_id}/report?format=markdown")
        assert res.status_code == 200
        assert "text/markdown" in res.headers["content-type"]

        md_text = res.text
        assert "# Technical Interview Performance Report: sample/repo" in md_text
        assert "## Overview" in md_text
        assert f"- **Interview ID:** `{interview_id}`" in md_text
        assert "## Executive Summary" in md_text
        assert "## Core Dimension Breakdown" in md_text
        assert "| Rubric Dimension | Score (1-5) | Score (0-10) | Strengths | Gaps |" in md_text
        assert "## Turn-by-Turn Scorecards" in md_text

    def test_get_report_in_progress_interview_returns_409(self, api_client: TestClient) -> None:
        create_res = api_client.post(
            "/api/interviews",
            json={"repo_id": "sample/repo", "max_turns": 2},
        )
        assert create_res.status_code == 201
        interview_id = create_res.json()["interview_id"]

        # Request report before completing the session
        res = api_client.get(f"/api/interviews/{interview_id}/report")
        assert res.status_code == 409
        assert "waiting_for_answer" in res.json()["detail"]
        assert "Only completed interviews" in res.json()["detail"]

    def test_get_report_unknown_interview_returns_404(self, api_client: TestClient) -> None:
        res = api_client.get("/api/interviews/int_nonexistent_999/report")
        assert res.status_code == 404
        assert "int_nonexistent_999" in res.json()["detail"]

    def test_get_report_invalid_format_rejected(self, api_client: TestClient) -> None:
        interview_id = _complete_one_turn_interview(api_client)

        res = api_client.get(f"/api/interviews/{interview_id}/report?format=pdf")
        assert res.status_code == 422
