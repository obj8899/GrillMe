"""Local ONNX-based embedding provider using all-MiniLM-L6-v2."""

from typing import Any

from backend.app.rag.embeddings.base import BaseEmbeddingProvider
from backend.app.rag.exceptions import EmbeddingError

SUPPORTED_LOCAL_MODELS: tuple[str, ...] = ("all-MiniLM-L6-v2",)


class LocalEmbeddingProvider(BaseEmbeddingProvider):
    """Local embedding provider utilizing ChromaDB's ONNX-based all-MiniLM-L6-v2.

    Runs entirely locally on CPU without requiring external API keys or PyTorch dependencies.
    Produces dense 384-dimensional normalized vectors.

    In v1, GrillMe strictly supports 'all-MiniLM-L6-v2' (384 dimensions) via ChromaDB's
    built-in ONNX engine. Arbitrary model names or mismatched dimensions are rejected.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", dimension: int = 384) -> None:
        if model_name not in SUPPORTED_LOCAL_MODELS:
            raise EmbeddingError(
                f"Unsupported local embedding model '{model_name}'. "
                f"In v1, GrillMe strictly supports {SUPPORTED_LOCAL_MODELS} via ChromaDB ONNX."
            )
        if dimension != 384:
            raise EmbeddingError(
                f"Unsupported embedding dimension {dimension}. "
                "The 'all-MiniLM-L6-v2' ONNX model strictly requires dimension=384."
            )
        self._model_name = model_name
        self._dimension = dimension
        self._ef: Any = None

    def _get_ef(self) -> Any:
        """Lazy-initialize the Chroma embedding function."""
        if self._ef is None:
            try:
                from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

                self._ef = DefaultEmbeddingFunction()
            except Exception as exc:
                raise EmbeddingError(
                    f"Failed to initialize local ONNX embedding model '{self._model_name}': {exc}"
                ) from exc
        return self._ef

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def model_name(self) -> str:
        return self._model_name

    def embed_text(self, text: str) -> list[float]:
        """Embed a single text string."""
        if not text or not text.strip():
            # Fallback zero vector for completely empty input
            return [0.0] * self._dimension

        batch_result = self.embed_batch([text])
        if not batch_result:
            raise EmbeddingError("Embedding model returned empty result for single text.")
        return batch_result[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of text strings."""
        if not texts:
            return []

        # Replace empty strings with a minimal placeholder to prevent ONNX runtime errors
        sanitized = [t if t and t.strip() else " " for t in texts]

        try:
            ef = self._get_ef()
            raw_embeddings = ef(sanitized)
            # Ensure Python float list output
            result: list[list[float]] = []
            for emb in raw_embeddings:
                if hasattr(emb, "tolist"):
                    result.append([float(x) for x in emb.tolist()])
                else:
                    result.append([float(x) for x in emb])
            return result
        except Exception as exc:
            raise EmbeddingError(f"Embedding generation failed: {exc}") from exc
