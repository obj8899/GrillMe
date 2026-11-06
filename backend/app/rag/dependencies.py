"""FastAPI dependencies for injecting RAG services, embedding providers, and vector stores."""

from functools import lru_cache
from typing import Annotated

from fastapi import Depends

from backend.app.core.config import settings
from backend.app.rag.embeddings.base import BaseEmbeddingProvider
from backend.app.rag.embeddings.local import LocalEmbeddingProvider
from backend.app.rag.services.indexing_service import IndexingService
from backend.app.rag.services.retrieval_service import RetrievalService
from backend.app.rag.vector_store.base import VectorStore
from backend.app.rag.vector_store.chroma_store import ChromaVectorStore


@lru_cache(maxsize=1)
def get_embedding_provider() -> BaseEmbeddingProvider:
    """Return shared embedding provider instance (defaults to local ONNX model)."""
    return LocalEmbeddingProvider(
        model_name=settings.embedding_model_name,
        dimension=settings.embedding_dimension,
    )


@lru_cache(maxsize=1)
def get_vector_store() -> VectorStore:
    """Return shared ChromaVectorStore instance backed by persistent disk storage."""
    return ChromaVectorStore(
        persist_directory=settings.chroma_persist_directory,
        collection_name=settings.chroma_collection_name,
    )


def get_indexing_service(
    vector_store: Annotated[VectorStore, Depends(get_vector_store)],
    embedding_provider: Annotated[BaseEmbeddingProvider, Depends(get_embedding_provider)],
) -> IndexingService:
    """Provide IndexingService with injected store and embedding dependencies."""
    return IndexingService(
        vector_store=vector_store,
        embedding_provider=embedding_provider,
        batch_size=settings.embedding_batch_size,
    )


def get_retrieval_service(
    vector_store: Annotated[VectorStore, Depends(get_vector_store)],
    embedding_provider: Annotated[BaseEmbeddingProvider, Depends(get_embedding_provider)],
) -> RetrievalService:
    """Provide RetrievalService with injected store and embedding dependencies."""
    return RetrievalService(
        vector_store=vector_store,
        embedding_provider=embedding_provider,
        default_top_k=settings.retrieval_default_top_k,
    )
