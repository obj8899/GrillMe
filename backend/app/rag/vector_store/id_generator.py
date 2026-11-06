"""Deterministic chunk ID generation for idempotent RAG indexing."""

import hashlib

from backend.app.ingestion.models import CodeChunk


def generate_deterministic_chunk_id(repo_id: str, chunk: CodeChunk) -> str:
    """Derive a deterministic chunk ID for a CodeChunk.

    Combines canonical repository ID, relative file path, chunk type, symbol name,
    start line, and a SHA-256 fingerprint of the chunk content.

    Ensures that re-indexing the same repository content generates identical chunk IDs,
    preventing duplicate embeddings and preserving referential integrity.

    Args:
        repo_id: Canonical repository identifier (e.g. 'owner/repo').
        chunk: The structured CodeChunk to identify.

    Returns:
        Deterministic string ID suitable as a vector database primary key.
    """
    normalized_repo = repo_id.strip().lower()
    normalized_path = chunk.file_path.strip().replace("\\", "/")
    chunk_type = chunk.chunk_type.strip().lower()
    symbol = (chunk.symbol_name or "none").strip()
    start_line = chunk.start_line if chunk.start_line is not None else 0

    content_hash = hashlib.sha256(chunk.content.encode("utf-8")).hexdigest()[:16]

    return f"{normalized_repo}:{normalized_path}:{chunk_type}:{symbol}:{start_line}:{content_hash}"
