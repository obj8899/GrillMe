"""Local ONNX-based embedding provider using all-MiniLM-L6-v2."""

import threading
from collections import OrderedDict
from typing import Any

from backend.app.rag.embeddings.base import BaseEmbeddingProvider
from backend.app.rag.exceptions import EmbeddingError

SUPPORTED_LOCAL_MODELS: tuple[str, ...] = ("all-MiniLM-L6-v2",)


class LocalEmbeddingProvider(BaseEmbeddingProvider):
    """Local embedding provider utilizing ChromaDB's ONNX-based all-MiniLM-L6-v2.

    Runs entirely locally on CPU without requiring external API keys or PyTorch dependencies.
    Produces dense 384-dimensional normalized vectors, and maintains a bounded thread-safe
    in-memory LRU cache to avoid redundant ONNX inference for repeated texts.

    In v1, GrillMe strictly supports 'all-MiniLM-L6-v2' (384 dimensions) via ChromaDB's
    built-in ONNX engine. Arbitrary model names or mismatched dimensions are rejected.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        dimension: int = 384,
        cache_maxsize: int = 512,
    ) -> None:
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
        self._cache_maxsize = max(0, int(cache_maxsize))
        self._ef: Any = None
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.ef_calls: int = 0

    def _get_ef(self) -> Any:
        """Lazy-initialize the Chroma embedding function under thread lock."""
        if self._ef is None:
            with self._lock:
                if self._ef is None:
                    try:
                        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

                        self._ef = DefaultEmbeddingFunction()
                    except Exception as exc:
                        raise EmbeddingError(
                            f"Failed to initialize local ONNX embedding model "
                            f"'{self._model_name}': {exc}"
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
        """Embed a batch of text strings, reusing bounded cached embeddings when present."""
        if not texts:
            return []

        # Replace empty strings with a minimal placeholder to prevent ONNX runtime errors
        sanitized = [t if t and t.strip() else " " for t in texts]
        out: list[list[float] | None] = [None] * len(sanitized)
        missing_texts: list[str] = []
        missing_positions: dict[str, list[int]] = {}

        if self._cache_maxsize > 0:
            with self._lock:
                for idx, txt in enumerate(sanitized):
                    cached = self._cache.get(txt)
                    if cached is not None:
                        self._cache.move_to_end(txt)
                        self.cache_hits += 1
                        out[idx] = list(cached)
                    else:
                        self.cache_misses += 1
                        if txt not in missing_positions:
                            missing_positions[txt] = []
                            missing_texts.append(txt)
                        missing_positions[txt].append(idx)
        else:
            missing_texts = list(dict.fromkeys(sanitized))
            for idx, txt in enumerate(sanitized):
                self.cache_misses += 1
                missing_positions.setdefault(txt, []).append(idx)

        if missing_texts:
            try:
                ef = self._get_ef()
                with self._lock:
                    self.ef_calls += 1
                raw_embeddings = ef(missing_texts)
                computed: list[list[float]] = []
                for emb in raw_embeddings:
                    if hasattr(emb, "tolist"):
                        computed.append([float(x) for x in emb.tolist()])
                    else:
                        computed.append([float(x) for x in emb])

                with self._lock:
                    for txt, vec in zip(missing_texts, computed, strict=True):
                        if self._cache_maxsize > 0:
                            self._cache[txt] = list(vec)
                            self._cache.move_to_end(txt)
                            while len(self._cache) > self._cache_maxsize:
                                self._cache.popitem(last=False)
                        for idx in missing_positions[txt]:
                            out[idx] = list(vec)
            except Exception as exc:
                raise EmbeddingError(f"Embedding generation failed: {exc}") from exc

        return [v if v is not None else [0.0] * self._dimension for v in out]
