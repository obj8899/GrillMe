"""Tests for vector embedding providers (mock and local ONNX)."""

import math

import pytest

from backend.app.rag.embeddings.base import BaseEmbeddingProvider
from backend.app.rag.embeddings.local import LocalEmbeddingProvider
from backend.app.rag.embeddings.mock import MockEmbeddingProvider
from backend.app.rag.exceptions import EmbeddingError


def test_mock_embedding_provider_dimension_and_model_name() -> None:
    provider = MockEmbeddingProvider(dimension=384, model_name="mock-model")
    assert provider.dimension == 384
    assert provider.model_name == "mock-model"
    assert isinstance(provider, BaseEmbeddingProvider)


def test_mock_embedding_provider_deterministic() -> None:
    provider = MockEmbeddingProvider(dimension=384)
    text = "def calculate_total(items: list[int]) -> int: return sum(items)"

    vec1 = provider.embed_text(text)
    vec2 = provider.embed_text(text)

    assert len(vec1) == 384
    assert vec1 == vec2

    # Different text produces different vector
    vec3 = provider.embed_text("class DatabaseConnection: pass")
    assert vec1 != vec3


def test_mock_embedding_provider_unit_normalization() -> None:
    provider = MockEmbeddingProvider(dimension=384)
    vec = provider.embed_text("import fastapi\napp = fastapi.FastAPI()")

    norm = math.sqrt(sum(x * x for x in vec))
    assert pytest.approx(norm, abs=1e-5) == 1.0


def test_mock_embedding_provider_batch() -> None:
    provider = MockEmbeddingProvider(dimension=384)
    texts = [
        "function parseCode() { return true; }",
        "interface User { id: string; name: string; }",
        "",
    ]
    batch_vecs = provider.embed_batch(texts)

    assert len(batch_vecs) == 3
    assert len(batch_vecs[0]) == 384
    assert len(batch_vecs[1]) == 384
    assert batch_vecs[0] == provider.embed_text(texts[0])
    assert batch_vecs[1] == provider.embed_text(texts[1])


def test_local_embedding_provider_dimensions_and_batch() -> None:
    provider = LocalEmbeddingProvider()
    assert provider.dimension == 384
    assert provider.model_name == "all-MiniLM-L6-v2"

    texts = [
        "def extract_zipball_safely(zip_bytes: bytes, destination: Path): pass",
        "class CodeChunk(BaseModel): pass",
    ]
    embeddings = provider.embed_batch(texts)

    assert len(embeddings) == 2
    assert len(embeddings[0]) == 384
    assert len(embeddings[1]) == 384

    # Single text embedding
    single = provider.embed_text(texts[0])
    assert len(single) == 384
    # Check that identical texts produce very close cosine similarity
    dot = sum(a * b for a, b in zip(single, embeddings[0], strict=False))
    assert pytest.approx(dot, abs=1e-3) == 1.0


def test_local_embedding_provider_empty_and_whitespace() -> None:
    provider = LocalEmbeddingProvider()
    empty_vec = provider.embed_text("")
    assert len(empty_vec) == 384
    assert all(x == 0.0 for x in empty_vec)

    batch_empty = provider.embed_batch([])
    assert batch_empty == []


def test_local_embedding_provider_model_validation() -> None:
    # Unsupported model name
    with pytest.raises(EmbeddingError, match="Unsupported local embedding model"):
        LocalEmbeddingProvider(model_name="openai/text-embedding-3-small")

    # Unsupported dimension
    with pytest.raises(EmbeddingError, match="Unsupported embedding dimension"):
        LocalEmbeddingProvider(model_name="all-MiniLM-L6-v2", dimension=1536)
