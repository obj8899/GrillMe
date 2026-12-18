"""Base abstraction and record schemas for vector store implementations."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from backend.app.rag.models import QueryResult


@dataclass
class VectorRecord:
    """A single record to be indexed into a vector store."""

    id: str
    embedding: list[float]
    document: str
    metadata: dict[str, Any] = field(default_factory=dict)


class VectorStore(ABC):
    """Abstract interface defining required vector store operations.

    Ensures application logic (indexing, querying, deletion) remains decoupled
    from the underlying database engine (e.g. ChromaDB, Qdrant, pgvector).
    """

    @abstractmethod
    def upsert(self, records: list[VectorRecord]) -> int:
        """Insert or update vector records in the store.

        Args:
            records: List of VectorRecord items to store.

        Returns:
            Number of records successfully upserted.

        Raises:
            VectorStoreError: If the operation fails.
        """
        pass

    @abstractmethod
    def query(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[QueryResult]:
        """Perform similarity search for a query embedding with optional metadata filtering.

        Args:
            query_embedding: Dense embedding vector for the query.
            top_k: Maximum number of closest matches to return.
            where: Metadata filter dictionary (e.g. {"repo_id": "owner/repo"}).

        Returns:
            Ranked list of QueryResult instances with similarity scores and code snippets.

        Raises:
            VectorStoreError: If the query fails.
        """
        pass

    @abstractmethod
    def delete_by_repo(self, repo_id: str) -> int:
        """Delete all chunks and vectors associated with a repository.

        Args:
            repo_id: Canonical repository identifier.

        Returns:
            Number of records removed.

        Raises:
            VectorStoreError: If deletion fails.
        """
        pass

    @abstractmethod
    def get_repo_chunk_ids(self, repo_id: str) -> list[str]:
        """Return all chunk IDs currently stored for a specific repository.

        Args:
            repo_id: Canonical repository identifier.

        Returns:
            List of chunk ID strings.
        """
        pass

    @abstractmethod
    def delete_chunk_ids(self, repo_id: str, chunk_ids: list[str]) -> int:
        """Delete specific chunk IDs scoped strictly to a repository.

        Args:
            repo_id: Canonical repository identifier.
            chunk_ids: List of chunk IDs to delete.

        Returns:
            Number of records successfully deleted.

        Raises:
            VectorStoreError: If deletion fails.
        """
        pass

    @abstractmethod
    def count(self, repo_id: str | None = None) -> int:
        """Return the count of vector records in the store.

        Args:
            repo_id: Optional canonical repository ID to count only its chunks.

        Returns:
            Total count of matching records.
        """
        pass

    @abstractmethod
    def is_repo_indexed(self, repo_id: str) -> bool:
        """Check whether a repository has any indexed chunks in the store."""
        pass

    @abstractmethod
    def get_repo_languages(self, repo_id: str) -> list[str]:
        """Return distinct programming languages indexed for a repository."""
        pass

    def get_repo_metadata_summary(self, repo_id: str) -> dict[str, Any]:
        """Return version and file metadata summary for an indexed repository.

        Default implementation derives a deterministic index_fingerprint from
        get_repo_chunk_ids() without requiring subclasses to override.
        """
        import hashlib

        chunk_ids = sorted(self.get_repo_chunk_ids(repo_id))
        fingerprint = (
            hashlib.sha256(",".join(chunk_ids).encode("utf-8")).hexdigest()
            if chunk_ids
            else None
        )
        file_paths = sorted(
            {
                cid.split(":")[1]
                for cid in chunk_ids
                if len(cid.split(":")) >= 2 and cid.split(":")[1]
            }
        )
        return {
            "repo_id": repo_id.strip().lower(),
            "chunk_count": len(chunk_ids),
            "index_fingerprint": fingerprint,
            "content_hashes": [],
            "commit_shas": [],
            "file_paths": file_paths,
        }

    def get_chunks_by_file_paths(
        self, repo_id: str, file_paths: list[str]
    ) -> list[QueryResult]:
        """Optional metadata lookup returning chunks matching exact repository file paths."""
        _ = (repo_id, file_paths)
        return []
