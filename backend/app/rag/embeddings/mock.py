"""Deterministic mock embedding provider for fast unit tests without network/ONNX dependencies."""

import hashlib
import math

from backend.app.rag.embeddings.base import BaseEmbeddingProvider


class MockEmbeddingProvider(BaseEmbeddingProvider):
    """Deterministic embedding provider for testing.

    Generates pseudo-random, deterministic unit vectors by hashing the input text with SHA-256.
    Identical strings produce identical vectors; different strings produce distinct vectors.
    """

    def __init__(self, dimension: int = 384, model_name: str = "mock-minilm") -> None:
        self._dimension = dimension
        self._model_name = model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def model_name(self) -> str:
        return self._model_name

    def embed_text(self, text: str) -> list[float]:
        """Produce a deterministic, normalized vector for the input text."""
        if not text:
            return [0.0] * self._dimension

        raw_vec: list[float] = []
        # Expand deterministic pseudo-random floats using rolling SHA-256 digest
        seed_bytes = text.encode("utf-8")
        counter = 0
        while len(raw_vec) < self._dimension:
            digest = hashlib.sha256(seed_bytes + counter.to_bytes(4, "big")).digest()
            for i in range(0, len(digest), 4):
                if len(raw_vec) >= self._dimension:
                    break
                val = int.from_bytes(digest[i : i + 4], "big", signed=True)
                raw_vec.append(float(val) / 2147483648.0)
            counter += 1

        # L2-normalize vector to unit length
        norm = math.sqrt(sum(x * x for x in raw_vec))
        if norm > 0:
            return [x / norm for x in raw_vec]
        return [0.0] * self._dimension

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Produce deterministic embeddings for a batch of texts."""
        return [self.embed_text(t) for t in texts]
