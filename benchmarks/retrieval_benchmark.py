"""Retrieval Evaluation Benchmark for GrillMe RAG subsystem.

Indexes GrillMe's own codebase and evaluates semantic search recall and ranking
across a set of realistic technical interview and architectural queries.
"""

import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from backend.app.ingestion.models import CodeChunk  # noqa: E402
from backend.app.ingestion.parsers import ChunkContext, ParserRegistry  # noqa: E402
from backend.app.rag.embeddings.local import LocalEmbeddingProvider  # noqa: E402
from backend.app.rag.models import SearchRequest  # noqa: E402
from backend.app.rag.services.indexing_service import IndexingService  # noqa: E402
from backend.app.rag.services.retrieval_service import RetrievalService  # noqa: E402
from backend.app.rag.vector_store.chroma_store import ChromaVectorStore  # noqa: E402


@dataclass
class BenchmarkQuery:
    query: str
    expected_file_suffix: str
    expected_symbol: str | None = None
    description: str = ""


BENCHMARK_QUERIES: list[BenchmarkQuery] = [
    BenchmarkQuery(
        query="archive extraction zip slip safe path validation",
        expected_file_suffix="ingestion/github_client.py",
        expected_symbol="extract_zipball_safely",
        description="Verify archive path traversal prevention",
    ),
    BenchmarkQuery(
        query="JavaScript TypeScript tree-sitter AST syntax chunking",
        expected_file_suffix="ingestion/parsers/js_ts_parser.py",
        expected_symbol="JsTsParser",
        description="Verify Tree-sitter JS/TS chunk parsing",
    ),
    BenchmarkQuery(
        query="Python AST function class method visitor chunking",
        expected_file_suffix="ingestion/parsers/python_parser.py",
        expected_symbol="PythonParser",
        description="Verify Python AST parser",
    ),
    BenchmarkQuery(
        query="FastAPI application configuration environment settings Pydantic",
        expected_file_suffix="core/config.py",
        expected_symbol="Settings",
        description="Verify central Pydantic settings",
    ),
    BenchmarkQuery(
        query="Binary file detection extension filtering skip rules",
        expected_file_suffix="ingestion/file_filter.py",
        expected_symbol="FileFilter",
        description="Verify file selection filter",
    ),
    BenchmarkQuery(
        query="Deterministic chunk ID hash fingerprint generation",
        expected_file_suffix="rag/vector_store/id_generator.py",
        expected_symbol="generate_deterministic_chunk_id",
        description="Verify deterministic chunk ID assignment",
    ),
    BenchmarkQuery(
        query="ChromaDB persistent collection cosine distance vector store",
        expected_file_suffix="rag/vector_store/chroma_store.py",
        expected_symbol="ChromaVectorStore",
        description="Verify Chroma persistent vector store",
    ),
    BenchmarkQuery(
        query="Semantic code search repository scoping multi-tenant isolation",
        expected_file_suffix="rag/services/retrieval_service.py",
        expected_symbol="RetrievalService",
        description="Verify retrieval service and repository scoping",
    ),
]


def collect_repo_chunks(base_dir: Path, repo_id: str = "obj8899/grillme") -> list[CodeChunk]:
    """Parse local codebase files into structured CodeChunk objects."""
    parsers = ParserRegistry()
    owner, name = repo_id.split("/")
    all_chunks: list[CodeChunk] = []

    source_dir = base_dir / "backend" / "app"
    for py_file in source_dir.rglob("*.py"):
        rel_path = py_file.relative_to(base_dir).as_posix()
        try:
            content = py_file.read_text(encoding="utf-8")
        except Exception:
            continue

        context = ChunkContext(
            repo_owner=owner,
            repo_name=name,
            repo_url=f"https://github.com/{repo_id}",
            branch_or_commit="main",
            file_path=rel_path,
            language="python",
        )
        parser = parsers.get_parser("python")
        chunks = parser.parse(content, context)
        all_chunks.extend(chunks)

    return all_chunks


def run_benchmark() -> dict[str, float]:
    """Run the complete retrieval benchmark and report ranking metrics."""
    print("=" * 70)
    print("GrillMe Phase 2 — RAG Retrieval Evaluation Benchmark")
    print("=" * 70)

    root = Path(__file__).resolve().parent.parent
    chunks = collect_repo_chunks(root)
    print(f"Collected {len(chunks)} code chunks from {root / 'backend' / 'app'}")

    with tempfile.TemporaryDirectory(
        prefix="grillme_bench_", ignore_cleanup_errors=True
    ) as temp_dir:
        embedder = LocalEmbeddingProvider()
        store = ChromaVectorStore(
            persist_directory=str(Path(temp_dir) / "chroma"),
            collection_name="benchmark_collection",
        )
        indexer = IndexingService(vector_store=store, embedding_provider=embedder)
        retriever = RetrievalService(vector_store=store, embedding_provider=embedder)

        # Index codebase chunks
        t0 = time.perf_counter()
        index_resp = indexer.index_chunks("obj8899/grillme", chunks)
        indexing_time = time.perf_counter() - t0
        print(f"Indexed {index_resp.chunks_indexed} chunks in {indexing_time:.2f}s\n")

        top_k = 5
        hits_at_1 = 0
        hits_at_3 = 0
        hits_at_5 = 0
        reciprocal_ranks: list[float] = []

        print(f"{'Query':<36} | {'Expected Suffix':<25} | {'Rank':<5} | {'Top Score':<9}")
        print("-" * 84)

        for bq in BENCHMARK_QUERIES:
            req = SearchRequest(
                repo_id="obj8899/grillme",
                query=bq.query,
                top_k=top_k,
            )
            res = retriever.search(req)

            match_rank: int | None = None
            for idx, item in enumerate(res.results, start=1):
                norm_path = item.file_path.replace("\\", "/")
                if bq.expected_file_suffix in norm_path:
                    match_rank = idx
                    break

            rank_str = str(match_rank) if match_rank is not None else "MISS"
            top_score = f"{res.results[0].score:.4f}" if res.results else "N/A"
            q_disp = bq.query[:36]
            print(f"{q_disp:<36} | {bq.expected_file_suffix:<25} | {rank_str:<5} | {top_score:<9}")

            if match_rank == 1:
                hits_at_1 += 1
            if match_rank is not None and match_rank <= 3:
                hits_at_3 += 1
            if match_rank is not None and match_rank <= 5:
                hits_at_5 += 1

            if match_rank is not None:
                reciprocal_ranks.append(1.0 / match_rank)
            else:
                reciprocal_ranks.append(0.0)

        total = len(BENCHMARK_QUERIES)
        recall_at_1 = hits_at_1 / total
        recall_at_3 = hits_at_3 / total
        recall_at_5 = hits_at_5 / total
        mrr = sum(reciprocal_ranks) / total

        print("-" * 84)
        print(f"Recall@1: {recall_at_1:.2%} ({hits_at_1}/{total})")
        print(f"Recall@3: {recall_at_3:.2%} ({hits_at_3}/{total})")
        print(f"Recall@5: {recall_at_5:.2%} ({hits_at_5}/{total})")
        print(f"Mean Reciprocal Rank (MRR): {mrr:.4f}")
        print("=" * 70)

        return {
            "total_queries": float(total),
            "recall_at_1": recall_at_1,
            "recall_at_3": recall_at_3,
            "recall_at_5": recall_at_5,
            "mrr": mrr,
        }


if __name__ == "__main__":
    run_benchmark()
