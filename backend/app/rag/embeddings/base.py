"""Base abstraction for vector embedding providers."""

from abc import ABC, abstractmethod


class BaseEmbeddingProvider(ABC):
    """Abstract interface defining required capabilities of an embedding provider.

    Decouples vector representation generation from specific models or vector database
    integrations, allowing swap-in of local ONNX models, sentence-transformers, or API providers.
    """

    @abstractmethod
    def embed_text(self, text: str) -> list[float]:
        """Generate a dense vector embedding for a single text string.

        Args:
            text: Input string to embed.

        Returns:
            List of floats representing the embedding vector.

        Raises:
            EmbeddingError: If generation fails or text is invalid.
        """
        pass

    @abstractmethod
    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate dense vector embeddings for a list of text strings.

        Args:
            texts: List of input strings to embed.

        Returns:
            List of embedding vectors, matching the order of input texts.

        Raises:
            EmbeddingError: If batch generation fails.
        """
        pass

    @property
    @abstractmethod
    def dimension(self) -> int:
        """The dimensionality of vectors produced by this embedding provider."""
        pass

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Identifier of the underlying embedding model."""
        pass

