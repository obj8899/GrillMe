"""Service for semantic code search, query embedding, and repository-scoped retrieval."""

import time
from typing import Any

from backend.app.core.config import settings
from backend.app.ingestion.github_client import parse_and_validate_github_url
from backend.app.rag.embeddings.base import BaseEmbeddingProvider
from backend.app.rag.exceptions import (
    EmptyQueryError,
    InvalidRepoIdentifierError,
    RepositoryNotIndexedError,
)
from backend.app.rag.models import (
    DeleteResponse,
    RepositoryStatusResponse,
    SearchRequest,
    SearchResponse,
)
from backend.app.rag.vector_store.base import VectorStore


class RetrievalService:
    """Orchestrates query vectorization and repository-scoped similarity search."""

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_provider: BaseEmbeddingProvider,
        default_top_k: int = settings.retrieval_default_top_k,
    ) -> None:
        self.vector_store = vector_store
        self.embedding_provider = embedding_provider
        self.default_top_k = default_top_k

    @staticmethod
    def resolve_repo_id(repo_id: str | None = None, repo_url: str | None = None) -> str:
        """Resolve and normalize a canonical 'owner/repo' identifier.

        Accepts either an explicit repo_id ('owner/repo') or a full GitHub web URL.
        """
        if repo_id and repo_id.strip():
            raw_id = repo_id.strip()
            if "github.com" in raw_id:
                owner, repo = parse_and_validate_github_url(raw_id)
                return f"{owner.lower()}/{repo.lower()}"
            parts = [p.strip() for p in raw_id.split("/") if p.strip()]
            if len(parts) == 2:
                return f"{parts[0].lower()}/{parts[1].lower()}"
            raise InvalidRepoIdentifierError(repo_id)

        if repo_url and repo_url.strip():
            owner, repo = parse_and_validate_github_url(repo_url)
            return f"{owner.lower()}/{repo.lower()}"

        raise InvalidRepoIdentifierError("Neither 'repo_id' nor 'repo_url' was provided.")

    def search(self, request: SearchRequest) -> SearchResponse:
        """Execute semantic search scoped strictly to the target repository.

        Args:
            request: SearchRequest specifying query, target repository, and optional filters.

        Returns:
            SearchResponse containing ranked QueryResult code chunks.

        Raises:
            EmptyQueryError: If query is blank.
            RepositoryNotIndexedError: If the repository has not been indexed yet.
        """
        start_time = time.perf_counter()

        if not request.query or not request.query.strip():
            raise EmptyQueryError()

        repo_id = self.resolve_repo_id(request.repo_id, request.repo_url)

        if not self.vector_store.is_repo_indexed(repo_id):
            raise RepositoryNotIndexedError(repo_id)

        # Generate dense query embedding
        query_embedding = self.embedding_provider.embed_text(request.query)

        # Enforce strict repository isolation via metadata filters
        where_filter: dict[str, Any]
        if request.language and request.language.strip():
            where_filter = {
                "$and": [
                    {"repo_id": repo_id},
                    {"language": request.language.strip().lower()},
                ]
            }
        else:
            where_filter = {"repo_id": repo_id}

        top_k = request.top_k or self.default_top_k
        results = self.vector_store.query(
            query_embedding=query_embedding,
            top_k=top_k,
            where=where_filter,
        )

        duration_ms = round((time.perf_counter() - start_time) * 1000, 2)

        return SearchResponse(
            repo_id=repo_id,
            query=request.query,
            total_results=len(results),
            results=results,
            duration_ms=duration_ms,
        )

    def fetch_by_file_paths(self, repo_id: str, file_paths: list[str]) -> list[Any]:
        """Safely retrieve stored chunks matching explicit file paths when supported."""
        if not file_paths:
            return []
        try:
            canonical_id = self.resolve_repo_id(repo_id=repo_id)
            lookup_fn = getattr(self.vector_store, "get_chunks_by_file_paths", None)
            if callable(lookup_fn):
                res = lookup_fn(canonical_id, file_paths)
                return list(res) if isinstance(res, list) else []
        except Exception:
            return []
        return []

    def get_status(
        self,
        repo_id: str | None = None,
        repo_url: str | None = None,
    ) -> RepositoryStatusResponse:
        """Inspect indexing status and chunk count for a repository."""
        canonical_id = self.resolve_repo_id(repo_id, repo_url)
        is_indexed = self.vector_store.is_repo_indexed(canonical_id)
        total_chunks = self.vector_store.count(canonical_id)
        languages = self.vector_store.get_repo_languages(canonical_id) if is_indexed else []

        return RepositoryStatusResponse(
            repo_id=canonical_id,
            is_indexed=is_indexed,
            total_chunks=total_chunks,
            languages=languages,
        )

    def delete_repository(
        self,
        repo_id: str | None = None,
        repo_url: str | None = None,
    ) -> DeleteResponse:
        """Delete all vectors for a repository from the vector store."""
        canonical_id = self.resolve_repo_id(repo_id, repo_url)
        deleted_count = self.vector_store.delete_by_repo(canonical_id)

        return DeleteResponse(
            repo_id=canonical_id,
            chunks_deleted=deleted_count,
            status="deleted" if deleted_count > 0 else "not_found",
        )
