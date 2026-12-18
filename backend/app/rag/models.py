"""Pydantic data models for RAG indexing, search, and status operations."""

from typing import Any

from pydantic import BaseModel, Field


class QueryResult(BaseModel):
    """A retrieved code chunk with similarity scoring and source citation."""

    chunk_id: str = Field(..., description="Deterministic chunk identifier")
    repo_id: str = Field(..., description="Canonical repository identifier, e.g. 'owner/repo'")
    file_path: str = Field(..., description="Relative file path from repository root")
    language: str = Field(..., description="Programming language of the chunk")
    chunk_type: str = Field(..., description="Type of chunk (function, class, method, etc.)")
    symbol_name: str | None = Field(default=None, description="Enclosed symbol name if parsed")
    start_line: int | None = Field(default=None, description="1-based start line in source file")
    end_line: int | None = Field(default=None, description="1-based end line in source file")
    content: str = Field(..., description="Raw text or code content of the chunk")
    distance: float = Field(..., description="Raw distance metric from vector search")
    score: float = Field(..., description="Normalized similarity score in [0.0, 1.0]")
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Additional chunk attributes and citations"
    )


class SearchRequest(BaseModel):
    """Payload for executing semantic code search within a scoped repository."""

    repo_url: str | None = Field(
        default=None,
        description="Public GitHub repository URL (e.g. 'https://github.com/owner/repo')",
    )
    repo_id: str | None = Field(
        default=None,
        description="Canonical repository identifier (e.g. 'owner/repo')",
    )
    query: str = Field(
        ...,
        min_length=1,
        description="Natural language or code query to search for",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Maximum number of relevant chunks to retrieve",
    )
    language: str | None = Field(
        default=None,
        description="Optional language filter (e.g. 'python', 'typescript')",
    )


class SearchResponse(BaseModel):
    """Results returned from a semantic code retrieval query."""

    repo_id: str = Field(..., description="Canonical repository identifier scoped for this search")
    query: str = Field(..., description="Original search query")
    total_results: int = Field(..., description="Number of results matching the query")
    results: list[QueryResult] = Field(
        default_factory=list, description="Ranked list of relevant code chunks"
    )
    duration_ms: float | None = Field(default=None, description="Search duration in milliseconds")


class IndexRequest(BaseModel):
    """Payload for triggering ingestion and RAG vector indexing of a repository."""

    repo_url: str = Field(..., description="Public GitHub repository URL to ingest and index")
    force_reindex: bool = Field(
        default=False,
        description="Whether to clear existing chunks and re-index from scratch",
    )


class IndexResponse(BaseModel):
    """Summary outcome of a repository vector indexing operation."""

    repo_id: str = Field(..., description="Canonical repository identifier")
    status: str = Field(..., description="Outcome: 'success', 'already_indexed', or 'failed'")
    chunks_indexed: int = Field(..., description="Total vector embeddings generated and stored")
    chunks_skipped: int = Field(
        default=0, description="Total chunks skipped (e.g. duplicates or unchanged)"
    )
    stale_chunks_purged: int = Field(
        default=0, description="Total stale chunks removed during reconciliation"
    )
    duration_ms: float | None = Field(default=None, description="Indexing duration in milliseconds")
    index_fingerprint: str | None = Field(
        default=None,
        description="Deterministic SHA-256 fingerprint of the indexed chunk set",
    )


class RepositoryStatusResponse(BaseModel):
    """Index statistics for a specific repository in the vector database."""

    repo_id: str = Field(..., description="Canonical repository identifier")
    is_indexed: bool = Field(..., description="Whether this repository has any vectors stored")
    total_chunks: int = Field(..., description="Total chunks indexed for this repository")
    languages: list[str] = Field(
        default_factory=list, description="Distinct languages indexed for this repository"
    )


class DeleteResponse(BaseModel):
    """Outcome of removing a repository's vectors from the vector store."""

    repo_id: str = Field(..., description="Canonical repository identifier")
    chunks_deleted: int = Field(..., description="Number of vector records deleted")
    status: str = Field(..., description="Outcome of deletion operation")
