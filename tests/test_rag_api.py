"""Tests for RAG FastAPI endpoints (/api/rag/*)."""

from collections.abc import Generator
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from backend.app.main import app
from backend.app.rag.dependencies import get_embedding_provider, get_vector_store
from backend.app.rag.embeddings.mock import MockEmbeddingProvider
from backend.app.rag.vector_store.base import VectorRecord
from backend.app.rag.vector_store.chroma_store import ChromaVectorStore


@pytest.fixture
def mock_app_client(tmp_path: Path) -> Generator[TestClient, None, None]:
    """Configures TestClient with temporary isolated Chroma store and mock embedder."""
    test_store = ChromaVectorStore(
        persist_directory=str(tmp_path / "test_api_chroma"),
        collection_name="test_api_collection",
    )
    test_embedder = MockEmbeddingProvider()

    # Pre-populate indexed data for 'sample/repo'
    sample_doc = "def execute_pipeline(): return 'success'"
    test_store.upsert(
        [
            VectorRecord(
                id="sample/repo:pipe.py:function:execute_pipeline:1:abc123",
                embedding=test_embedder.embed_text(sample_doc),
                document=sample_doc,
                metadata={
                    "repo_id": "sample/repo",
                    "file_path": "pipe.py",
                    "language": "python",
                    "chunk_type": "function",
                    "symbol_name": "execute_pipeline",
                    "start_line": 1,
                    "end_line": 2,
                },
            )
        ]
    )

    app.dependency_overrides[get_vector_store] = lambda: test_store
    app.dependency_overrides[get_embedding_provider] = lambda: test_embedder

    with TestClient(app) as client:
        yield client

    app.dependency_overrides.clear()


def test_api_search_success(mock_app_client: TestClient) -> None:
    response = mock_app_client.post(
        "/api/rag/search",
        json={"repo_id": "sample/repo", "query": "pipeline execution", "top_k": 3},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["repo_id"] == "sample/repo"
    assert data["total_results"] == 1
    assert data["results"][0]["file_path"] == "pipe.py"
    assert data["results"][0]["symbol_name"] == "execute_pipeline"
    assert data["results"][0]["score"] >= 0.0


def test_api_search_empty_query_400(mock_app_client: TestClient) -> None:
    response = mock_app_client.post(
        "/api/rag/search",
        json={"repo_id": "sample/repo", "query": "   "},
    )
    assert response.status_code == 400
    assert "query cannot be empty" in response.json()["detail"].lower()


def test_api_search_unindexed_repo_404(mock_app_client: TestClient) -> None:
    response = mock_app_client.post(
        "/api/rag/search",
        json={"repo_id": "unknown/unindexed", "query": "some function"},
    )
    assert response.status_code == 404
    assert "has not been indexed" in response.json()["detail"].lower()


def test_api_status_endpoint(mock_app_client: TestClient) -> None:
    # Indexed repo
    resp = mock_app_client.get("/api/rag/status?repo_id=sample/repo")
    assert resp.status_code == 200
    assert resp.json()["is_indexed"] is True
    assert resp.json()["total_chunks"] == 1
    assert resp.json()["languages"] == ["python"]

    # Unindexed repo
    resp_unindexed = mock_app_client.get("/api/rag/status?repo_id=not/indexed")
    assert resp_unindexed.status_code == 200
    assert resp_unindexed.json()["is_indexed"] is False
    assert resp_unindexed.json()["total_chunks"] == 0


def test_api_delete_endpoint(mock_app_client: TestClient) -> None:
    resp = mock_app_client.delete("/api/rag/repository?repo_id=sample/repo")
    assert resp.status_code == 200
    assert resp.json()["chunks_deleted"] == 1
    assert resp.json()["status"] == "deleted"

    # Status after deletion
    status_resp = mock_app_client.get("/api/rag/status?repo_id=sample/repo")
    assert status_resp.json()["is_indexed"] is False


def test_api_index_invalid_url_400(mock_app_client: TestClient) -> None:
    response = mock_app_client.post(
        "/api/rag/index",
        json={"repo_url": "https://gitlab.com/not/github"},
    )
    assert response.status_code == 400
