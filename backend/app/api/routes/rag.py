"""API routes for RAG indexing, semantic search, status inspection, and index management."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status

from backend.app.ingestion.models import (
    EmptyRepoError,
    IngestionError,
    InvalidRepoUrlError,
    RepoAccessError,
    RepoLimitExceededError,
    RepoNotFoundError,
)
from backend.app.rag.dependencies import get_indexing_service, get_retrieval_service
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
    RepositoryStatusResponse,
    SearchRequest,
    SearchResponse,
)
from backend.app.rag.services.indexing_service import IndexingService
from backend.app.rag.services.retrieval_service import RetrievalService

router = APIRouter(prefix="/rag", tags=["rag"])


@router.post(
    "/index",
    response_model=IndexResponse,
    status_code=status.HTTP_200_OK,
    summary="Ingest and vector-index a GitHub repository",
    description=(
        "Clones/fetches the repository archive safely, parses source files into chunks, "
        "computes dense embeddings, and stores them in the persistent vector database."
    ),
)
async def index_repository(
    request: IndexRequest,
    indexing_service: Annotated[IndexingService, Depends(get_indexing_service)],
) -> IndexResponse:
    """Trigger the complete ingestion and vector indexing pipeline for a repository."""
    try:
        index_response, _ = await indexing_service.index_repository(
            repo_url=request.repo_url,
            force_reindex=request.force_reindex,
        )
        return index_response
    except InvalidRepoUrlError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=exc.message,
        ) from exc
    except RepoNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=exc.message,
        ) from exc
    except EmptyRepoError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=exc.message,
        ) from exc
    except RepoLimitExceededError as exc:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=exc.message,
        ) from exc
    except (RepoAccessError, IngestionError) as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail=exc.message,
        ) from exc
    except VectorStoreError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Vector storage error: {exc.message}",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Unexpected error during repository indexing: {exc}",
        ) from exc


@router.post(
    "/search",
    response_model=SearchResponse,
    status_code=status.HTTP_200_OK,
    summary="Semantic code search within a scoped repository",
    description=(
        "Embeds the user query, searches the persistent vector store with repository scoping, "
        "and returns ranked code chunks with similarity scores and citations."
    ),
)
def search_repository(
    request: SearchRequest,
    retrieval_service: Annotated[RetrievalService, Depends(get_retrieval_service)],
) -> SearchResponse:
    """Execute similarity search against indexed code chunks for a specific repository."""
    try:
        return retrieval_service.search(request)
    except EmptyQueryError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=exc.message,
        ) from exc
    except InvalidRepoIdentifierError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=exc.message,
        ) from exc
    except RepositoryNotIndexedError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=exc.message,
        ) from exc
    except RAGError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail=exc.message,
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Unexpected error during code search: {exc}",
        ) from exc


@router.get(
    "/status",
    response_model=RepositoryStatusResponse,
    status_code=status.HTTP_200_OK,
    summary="Get repository indexing status and chunk count",
    description="Check if a repository is indexed in the vector store and inspect chunk stats.",
)
def get_repository_status(
    retrieval_service: Annotated[RetrievalService, Depends(get_retrieval_service)],
    repo_id: Annotated[
        str | None,
        Query(description="Repository identifier (e.g. 'owner/repo')"),
    ] = None,
    repo_url: Annotated[
        str | None,
        Query(description="GitHub repository web URL"),
    ] = None,
) -> RepositoryStatusResponse:
    """Retrieve indexing state and chunk statistics for a repository."""
    try:
        return retrieval_service.get_status(repo_id=repo_id, repo_url=repo_url)
    except InvalidRepoIdentifierError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=exc.message,
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to check repository status: {exc}",
        ) from exc


@router.delete(
    "/repository",
    response_model=DeleteResponse,
    status_code=status.HTTP_200_OK,
    summary="Delete indexed vectors for a repository",
    description="Removes all vectors, chunks, and metadata for the specified repository.",
)
def delete_repository_index(
    retrieval_service: Annotated[RetrievalService, Depends(get_retrieval_service)],
    repo_id: Annotated[
        str | None,
        Query(description="Repository identifier (e.g. 'owner/repo')"),
    ] = None,
    repo_url: Annotated[
        str | None,
        Query(description="GitHub repository web URL"),
    ] = None,
) -> DeleteResponse:
    """Remove repository chunks from the vector store."""
    try:
        return retrieval_service.delete_repository(repo_id=repo_id, repo_url=repo_url)
    except InvalidRepoIdentifierError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=exc.message,
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to delete repository index: {exc}",
        ) from exc
