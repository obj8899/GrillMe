"""Exceptions for the RAG and Vector Store subsystems."""


class RAGError(Exception):
    """Base exception for all RAG and vector store errors."""

    def __init__(self, message: str, status_code: int = 500) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class EmbeddingError(RAGError):
    """Raised when generating embeddings fails."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=500)


class VectorStoreError(RAGError):
    """Raised when vector database read/write operations fail."""

    def __init__(self, message: str, status_code: int = 500) -> None:
        super().__init__(message, status_code=status_code)


class RepositoryNotIndexedError(RAGError):
    """Raised when attempting to retrieve chunks for a repository that is not indexed."""

    def __init__(self, repo_id: str) -> None:
        super().__init__(
            f"Repository '{repo_id}' has not been indexed yet. Please index it before searching.",
            status_code=404,
        )
        self.repo_id = repo_id


class EmptyQueryError(RAGError):
    """Raised when a search query is empty or whitespace only."""

    def __init__(self, message: str = "Search query cannot be empty or whitespace only.") -> None:
        super().__init__(message, status_code=400)


class InvalidRepoIdentifierError(RAGError):
    """Raised when a repository identifier cannot be resolved or parsed."""

    def __init__(self, identifier: str) -> None:
        msg = (
            f"Invalid repository identifier: '{identifier}'. "
            "Expected 'owner/repo' or a valid GitHub URL."
        )
        super().__init__(msg, status_code=400)
        self.identifier = identifier
