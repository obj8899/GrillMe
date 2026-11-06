"""Tests for ChromaVectorStore and deterministic chunk ID generation."""

from pathlib import Path

from backend.app.ingestion.models import CodeChunk
from backend.app.rag.embeddings.mock import MockEmbeddingProvider
from backend.app.rag.vector_store.base import VectorRecord
from backend.app.rag.vector_store.chroma_store import ChromaVectorStore
from backend.app.rag.vector_store.id_generator import generate_deterministic_chunk_id


def test_deterministic_chunk_id_idempotency() -> None:
    chunk1 = CodeChunk(
        repo_owner="testowner",
        repo_name="testrepo",
        repo_url="https://github.com/testowner/testrepo",
        file_path="src/utils.py",
        language="python",
        content="def add(a: int, b: int) -> int:\n    return a + b\n",
        chunk_index=0,
        start_line=1,
        end_line=2,
        symbol_name="add",
        chunk_type="function",
    )
    chunk2 = CodeChunk(
        repo_owner="testowner",
        repo_name="testrepo",
        repo_url="https://github.com/testowner/testrepo",
        file_path="src/utils.py",
        language="python",
        content="def add(a: int, b: int) -> int:\n    return a + b\n",
        chunk_index=0,
        start_line=1,
        end_line=2,
        symbol_name="add",
        chunk_type="function",
    )

    id1 = generate_deterministic_chunk_id("testowner/testrepo", chunk1)
    id2 = generate_deterministic_chunk_id("testowner/testrepo", chunk2)

    assert id1 == id2
    assert id1.startswith("testowner/testrepo:src/utils.py:function:add:1:")

    # Changing content produces different fingerprint
    chunk_modified = CodeChunk(
        repo_owner="testowner",
        repo_name="testrepo",
        repo_url="https://github.com/testowner/testrepo",
        file_path="src/utils.py",
        language="python",
        content="def add(a: int, b: int) -> int:\n    return a + b + 1\n",
        chunk_index=0,
        start_line=1,
        end_line=2,
        symbol_name="add",
        chunk_type="function",
    )
    id3 = generate_deterministic_chunk_id("testowner/testrepo", chunk_modified)
    assert id1 != id3


def test_chroma_vector_store_crud_and_isolation(tmp_path: Path) -> None:
    store = ChromaVectorStore(
        persist_directory=str(tmp_path / "chroma"),
        collection_name="test_collection",
    )
    embedder = MockEmbeddingProvider()

    # Create records for repo_a
    doc_a1 = "def authenticate_user(): pass"
    doc_a2 = "class DatabasePool: pass"
    records_a = [
        VectorRecord(
            id="repo_a:auth.py:0",
            embedding=embedder.embed_text(doc_a1),
            document=doc_a1,
            metadata={
                "repo_id": "org_a/repo_a",
                "file_path": "auth.py",
                "language": "python",
                "chunk_type": "function",
                "start_line": 1,
                "end_line": 2,
            },
        ),
        VectorRecord(
            id="repo_a:db.py:0",
            embedding=embedder.embed_text(doc_a2),
            document=doc_a2,
            metadata={
                "repo_id": "org_a/repo_a",
                "file_path": "db.py",
                "language": "python",
                "chunk_type": "class",
                "start_line": 1,
                "end_line": 5,
            },
        ),
    ]

    # Create records for repo_b
    doc_b1 = "const authenticateAdmin = () => {};"
    records_b = [
        VectorRecord(
            id="repo_b:auth.ts:0",
            embedding=embedder.embed_text(doc_b1),
            document=doc_b1,
            metadata={
                "repo_id": "org_b/repo_b",
                "file_path": "auth.ts",
                "language": "typescript",
                "chunk_type": "function",
                "start_line": 1,
                "end_line": 2,
            },
        )
    ]

    # Upsert records
    upserted_a = store.upsert(records_a)
    upserted_b = store.upsert(records_b)

    assert upserted_a == 2
    assert upserted_b == 1
    assert store.count() == 3
    assert store.count("org_a/repo_a") == 2
    assert store.count("org_b/repo_b") == 1
    assert store.is_repo_indexed("org_a/repo_a") is True
    assert store.is_repo_indexed("org_c/repo_c") is False

    # Check language inspection
    assert store.get_repo_languages("org_a/repo_a") == ["python"]
    assert store.get_repo_languages("org_b/repo_b") == ["typescript"]

    # Verify Strict Multi-Tenant Repository Isolation
    query_vec = embedder.embed_text("authenticate user")

    results_a = store.query(query_vec, top_k=5, where={"repo_id": "org_a/repo_a"})
    assert len(results_a) > 0
    for r in results_a:
        assert r.repo_id == "org_a/repo_a"
        assert r.score >= 0.0
        assert r.score <= 1.0

    # Querying repo_b returns ONLY repo_b chunks
    results_b = store.query(query_vec, top_k=5, where={"repo_id": "org_b/repo_b"})
    assert len(results_b) == 1
    assert results_b[0].repo_id == "org_b/repo_b"
    assert results_b[0].file_path == "auth.ts"

    # Delete repo_a chunks
    deleted = store.delete_by_repo("org_a/repo_a")
    assert deleted == 2
    assert store.count("org_a/repo_a") == 0
    assert store.is_repo_indexed("org_a/repo_a") is False
    # repo_b chunks remain intact
    assert store.count("org_b/repo_b") == 1


def test_chroma_vector_store_chunk_id_operations(tmp_path: Path) -> None:
    store = ChromaVectorStore(
        persist_directory=str(tmp_path / "chroma_chunks"),
        collection_name="test_chunk_ops",
    )
    embedder = MockEmbeddingProvider()

    records = [
        VectorRecord(
            id="repo_x:file1.py:fn:foo:1:hash1",
            embedding=embedder.embed_text("def foo(): pass"),
            document="def foo(): pass",
            metadata={"repo_id": "org/repo_x", "file_path": "file1.py"},
        ),
        VectorRecord(
            id="repo_x:file2.py:fn:bar:10:hash2",
            embedding=embedder.embed_text("def bar(): pass"),
            document="def bar(): pass",
            metadata={"repo_id": "org/repo_x", "file_path": "file2.py"},
        ),
        VectorRecord(
            id="repo_y:file3.py:fn:baz:1:hash3",
            embedding=embedder.embed_text("def baz(): pass"),
            document="def baz(): pass",
            metadata={"repo_id": "org/repo_y", "file_path": "file3.py"},
        ),
    ]
    store.upsert(records)

    # Verify get_repo_chunk_ids
    ids_x = store.get_repo_chunk_ids("org/repo_x")
    assert len(ids_x) == 2
    assert set(ids_x) == {"repo_x:file1.py:fn:foo:1:hash1", "repo_x:file2.py:fn:bar:10:hash2"}

    # Delete single chunk ID scoped to repo_x
    deleted = store.delete_chunk_ids("org/repo_x", ["repo_x:file1.py:fn:foo:1:hash1"])
    assert deleted == 1

    remaining_x = store.get_repo_chunk_ids("org/repo_x")
    assert remaining_x == ["repo_x:file2.py:fn:bar:10:hash2"]

    # Verify repo_y is untouched
    ids_y = store.get_repo_chunk_ids("org/repo_y")
    assert ids_y == ["repo_y:file3.py:fn:baz:1:hash3"]


def test_chroma_vector_store_metadata_normalization(tmp_path: Path) -> None:
    store = ChromaVectorStore(
        persist_directory=str(tmp_path / "chroma_meta"),
        collection_name="test_meta_norm",
    )
    embedder = MockEmbeddingProvider()

    # Record 1: has valid symbol and line numbers
    # Record 2: has empty string symbol and 0 line numbers (absent optional values)
    records = [
        VectorRecord(
            id="repo:mod.py:fn:calc:15:abc",
            embedding=embedder.embed_text("def calc(): pass"),
            document="def calc(): pass",
            metadata={
                "repo_id": "org/repo",
                "file_path": "mod.py",
                "language": "python",
                "chunk_type": "function",
                "symbol_name": "calc",
                "start_line": 15,
                "end_line": 20,
            },
        ),
        VectorRecord(
            id="repo:readme.md:block:none:0:def",
            embedding=embedder.embed_text("# Readme Documentation"),
            document="# Readme Documentation",
            metadata={
                "repo_id": "org/repo",
                "file_path": "README.md",
                "language": "markdown",
                "chunk_type": "text_block",
                "symbol_name": "",
                "start_line": 0,
                "end_line": 0,
            },
        ),
    ]
    store.upsert(records)

    # Query for both
    results = store.query(
        query_embedding=embedder.embed_text("documentation and calc"),
        top_k=5,
        where={"repo_id": "org/repo"},
    )
    assert len(results) == 2

    res_by_path = {r.file_path: r for r in results}

    # Valid values preserved
    calc_res = res_by_path["mod.py"]
    assert calc_res.symbol_name == "calc"
    assert calc_res.start_line == 15
    assert calc_res.end_line == 20

    # Absent/zero values normalized to None
    readme_res = res_by_path["README.md"]
    assert readme_res.symbol_name is None
    assert readme_res.start_line is None
    assert readme_res.end_line is None
