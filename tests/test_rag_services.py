"""Tests for IndexingService and RetrievalService application logic."""

from pathlib import Path

import pytest

from backend.app.ingestion.models import CodeChunk
from backend.app.rag.embeddings.mock import MockEmbeddingProvider
from backend.app.rag.exceptions import (
    EmptyQueryError,
    InvalidRepoIdentifierError,
    RepositoryNotIndexedError,
)
from backend.app.rag.models import SearchRequest
from backend.app.rag.services.indexing_service import IndexingService
from backend.app.rag.services.retrieval_service import RetrievalService
from backend.app.rag.vector_store.chroma_store import ChromaVectorStore

ServiceTestSetup = tuple[
    ChromaVectorStore, MockEmbeddingProvider, IndexingService, RetrievalService
]


@pytest.fixture
def test_setup(tmp_path: Path) -> ServiceTestSetup:
    store = ChromaVectorStore(
        persist_directory=str(tmp_path / "chroma"),
        collection_name="service_test",
    )
    embedder = MockEmbeddingProvider()
    indexer = IndexingService(vector_store=store, embedding_provider=embedder, batch_size=10)
    retriever = RetrievalService(vector_store=store, embedding_provider=embedder, default_top_k=5)
    return store, embedder, indexer, retriever


def test_indexing_service_empty_chunks(test_setup: ServiceTestSetup) -> None:
    _, _, indexer, _ = test_setup
    resp = indexer.index_chunks(repo_id="owner/repo", chunks=[])
    assert resp.status == "success"
    assert resp.chunks_indexed == 0
    assert resp.chunks_skipped == 0


def test_indexing_service_idempotence(test_setup: ServiceTestSetup) -> None:
    store, _, indexer, _ = test_setup
    chunks = [
        CodeChunk(
            repo_owner="owner",
            repo_name="repo",
            repo_url="https://github.com/owner/repo",
            file_path="src/main.py",
            language="python",
            content="def run(): print('started')",
            chunk_index=0,
            start_line=1,
            end_line=2,
            symbol_name="run",
            chunk_type="function",
        ),
        CodeChunk(
            repo_owner="owner",
            repo_name="repo",
            repo_url="https://github.com/owner/repo",
            file_path="src/config.py",
            language="python",
            content="DEBUG = True",
            chunk_index=1,
            start_line=1,
            end_line=1,
            symbol_name=None,
            chunk_type="text_block",
        ),
    ]

    resp1 = indexer.index_chunks(repo_id="owner/repo", chunks=chunks)
    assert resp1.chunks_indexed == 2
    assert store.count("owner/repo") == 2

    # Second indexing run with identical chunks should update/overwrite without duplicates
    resp2 = indexer.index_chunks(repo_id="owner/repo", chunks=chunks)
    assert resp2.chunks_indexed == 2
    assert resp2.stale_chunks_purged == 0
    assert store.count("owner/repo") == 2


def test_indexing_service_reconciliation_purges_stale_vectors(test_setup: ServiceTestSetup) -> None:
    store, _, indexer, retriever = test_setup

    # 1. Initial indexing: 3 chunks in my/repo, 1 chunk in other/repo
    initial_chunks = [
        CodeChunk(
            repo_owner="my",
            repo_name="repo",
            repo_url="https://github.com/my/repo",
            file_path="src/kept.py",
            language="python",
            content="def kept(): return 'unchanged'",
            chunk_index=0,
            start_line=1,
            end_line=2,
            symbol_name="kept",
            chunk_type="function",
        ),
        CodeChunk(
            repo_owner="my",
            repo_name="repo",
            repo_url="https://github.com/my/repo",
            file_path="src/modified.py",
            language="python",
            content="def to_modify(): return 'v1'",
            chunk_index=1,
            start_line=1,
            end_line=2,
            symbol_name="to_modify",
            chunk_type="function",
        ),
        CodeChunk(
            repo_owner="my",
            repo_name="repo",
            repo_url="https://github.com/my/repo",
            file_path="src/to_delete.py",
            language="python",
            content="def will_be_deleted(): pass",
            chunk_index=2,
            start_line=1,
            end_line=2,
            symbol_name="will_be_deleted",
            chunk_type="function",
        ),
    ]
    other_chunk = [
        CodeChunk(
            repo_owner="other",
            repo_name="repo",
            repo_url="https://github.com/other/repo",
            file_path="src/other.py",
            language="python",
            content="def other(): pass",
            chunk_index=0,
            start_line=1,
            end_line=2,
            symbol_name="other",
            chunk_type="function",
        )
    ]
    indexer.index_chunks("my/repo", initial_chunks)
    indexer.index_chunks("other/repo", other_chunk)

    assert store.count("my/repo") == 3
    assert store.count("other/repo") == 1

    # 2. Re-indexing: kept.py is unchanged, modified.py has new content, to_delete.py is removed
    updated_chunks = [
        CodeChunk(
            repo_owner="my",
            repo_name="repo",
            repo_url="https://github.com/my/repo",
            file_path="src/kept.py",
            language="python",
            content="def kept(): return 'unchanged'",
            chunk_index=0,
            start_line=1,
            end_line=2,
            symbol_name="kept",
            chunk_type="function",
        ),
        CodeChunk(
            repo_owner="my",
            repo_name="repo",
            repo_url="https://github.com/my/repo",
            file_path="src/modified.py",
            language="python",
            content="def to_modify(): return 'v2_updated'",
            chunk_index=1,
            start_line=1,
            end_line=2,
            symbol_name="to_modify",
            chunk_type="function",
        ),
    ]

    reconcile_resp = indexer.index_chunks("my/repo", updated_chunks, force_reindex=False)

    # 2 chunks upserted (1 overwritten, 1 inserted), 2 stale chunks purged
    assert reconcile_resp.chunks_indexed == 2
    assert reconcile_resp.stale_chunks_purged == 2
    assert store.count("my/repo") == 2

    # Verify other/repo is completely untouched
    assert store.count("other/repo") == 1

    # Verify stale deleted chunk is gone from search
    search_del = retriever.search(
        SearchRequest(repo_id="my/repo", query="will_be_deleted", top_k=5)
    )
    for r in search_del.results:
        assert r.file_path != "src/to_delete.py"

    # Verify updated content is retrieved
    search_mod = retriever.search(
        SearchRequest(repo_id="my/repo", query="to_modify v2_updated", top_k=5)
    )
    assert any("v2_updated" in r.content for r in search_mod.results)
    assert not any("v1" in r.content for r in search_mod.results)


def test_retrieval_service_resolve_repo_id() -> None:
    resolve = RetrievalService.resolve_repo_id

    assert resolve(repo_id="fastapi/fastapi") == "fastapi/fastapi"
    assert resolve(repo_id="  Owner/Repo  ") == "owner/repo"
    assert resolve(repo_url="https://github.com/fastapi/fastapi") == "fastapi/fastapi"
    assert resolve(repo_url="https://github.com/fastapi/fastapi.git") == "fastapi/fastapi"

    with pytest.raises(InvalidRepoIdentifierError):
        resolve(repo_id="invalid_format_without_slash")

    with pytest.raises(InvalidRepoIdentifierError):
        resolve(repo_id=None, repo_url=None)


def test_retrieval_service_validation_and_errors(test_setup: ServiceTestSetup) -> None:
    _, _, _, retriever = test_setup

    # Empty query
    with pytest.raises(EmptyQueryError):
        retriever.search(SearchRequest(repo_id="owner/repo", query="   "))

    # Unindexed repository
    with pytest.raises(RepositoryNotIndexedError):
        retriever.search(SearchRequest(repo_id="unindexed/repo", query="find something"))


def test_retrieval_service_search_and_scoping(test_setup: ServiceTestSetup) -> None:
    store, _, indexer, retriever = test_setup

    chunks_a = [
        CodeChunk(
            repo_owner="org_a",
            repo_name="repo_a",
            repo_url="https://github.com/org_a/repo_a",
            file_path="auth.py",
            language="python",
            content="def verify_password(plain, hashed): return bcrypt.verify(plain, hashed)",
            chunk_index=0,
            start_line=1,
            end_line=2,
            symbol_name="verify_password",
            chunk_type="function",
        ),
        CodeChunk(
            repo_owner="org_a",
            repo_name="repo_a",
            repo_url="https://github.com/org_a/repo_a",
            file_path="auth.ts",
            language="typescript",
            content="export function verifyToken(token: string): boolean { return true; }",
            chunk_index=1,
            start_line=1,
            end_line=2,
            symbol_name="verifyToken",
            chunk_type="function",
        ),
    ]

    chunks_b = [
        CodeChunk(
            repo_owner="org_b",
            repo_name="repo_b",
            repo_url="https://github.com/org_b/repo_b",
            file_path="secret.py",
            language="python",
            content="SECRET_KEY = 'super_secret'",
            chunk_index=0,
            start_line=1,
            end_line=1,
            symbol_name=None,
            chunk_type="text_block",
        )
    ]

    indexer.index_chunks("org_a/repo_a", chunks_a)
    indexer.index_chunks("org_b/repo_b", chunks_b)

    # Search in org_a/repo_a
    search_req = SearchRequest(
        repo_id="org_a/repo_a",
        query="verify password and token",
        top_k=5,
    )
    resp = retriever.search(search_req)

    assert resp.repo_id == "org_a/repo_a"
    assert resp.total_results == 2
    for r in resp.results:
        assert r.repo_id == "org_a/repo_a"
        assert r.score >= 0.0
        assert r.score <= 1.0

    # Search with language filter
    search_req_filtered = SearchRequest(
        repo_id="org_a/repo_a",
        query="token",
        language="typescript",
    )
    resp_filtered = retriever.search(search_req_filtered)
    assert resp_filtered.total_results == 1
    assert resp_filtered.results[0].language == "typescript"
    assert resp_filtered.results[0].file_path == "auth.ts"

    # Status check
    status_a = retriever.get_status(repo_id="org_a/repo_a")
    assert status_a.is_indexed is True
    assert status_a.total_chunks == 2
    assert sorted(status_a.languages) == ["python", "typescript"]

    # Deletion
    del_resp = retriever.delete_repository(repo_id="org_a/repo_a")
    assert del_resp.chunks_deleted == 2
    assert del_resp.status == "deleted"

    status_after = retriever.get_status(repo_id="org_a/repo_a")
    assert status_after.is_indexed is False
    assert status_after.total_chunks == 0
