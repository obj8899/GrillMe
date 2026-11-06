"""RAG (Retrieval-Augmented Generation) package for GrillMe."""

from backend.app.rag.embeddings.base import BaseEmbeddingProvider
from backend.app.rag.embeddings.local import LocalEmbeddingProvider
from backend.app.rag.embeddings.mock import MockEmbeddingProvider
from backend.app.rag.exceptions import (
    EmptyQueryError,
    InvalidRepoIdentifierError,
    RAGError,
    RepositoryNotIndexedError,
    VectorStoreError,
)
from backend.app.rag.models import (
    DeleteResponse,
    IndexRequest,
    IndexResponse,
    QueryResult,
    RepositoryStatusResponse,
    SearchRequest,
    SearchResponse,
)
from backend.app.rag.services.indexing_service import IndexingService
from backend.app.rag.services.retrieval_service import RetrievalService
from backend.app.rag.vector_store.base import VectorRecord, VectorStore
from backend.app.rag.vector_store.chroma_store import ChromaVectorStore
from backend.app.rag.vector_store.id_generator import generate_deterministic_chunk_id

__all__ = [
    "BaseEmbeddingProvider",
    "LocalEmbeddingProvider",
    "MockEmbeddingProvider",
    "VectorRecord",
    "VectorStore",
    "ChromaVectorStore",
    "generate_deterministic_chunk_id",
    "IndexingService",
    "RetrievalService",
    "IndexRequest",
    "IndexResponse",
    "SearchRequest",
    "SearchResponse",
    "QueryResult",
    "RepositoryStatusResponse",
    "DeleteResponse",
    "RAGError",
    "EmptyQueryError",
    "InvalidRepoIdentifierError",
    "RepositoryNotIndexedError",
    "VectorStoreError",
]

