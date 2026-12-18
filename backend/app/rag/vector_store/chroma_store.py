"""ChromaDB implementation of the VectorStore interface."""

from pathlib import Path
from typing import Any, cast

import chromadb

from backend.app.rag.exceptions import VectorStoreError
from backend.app.rag.models import QueryResult
from backend.app.rag.vector_store.base import VectorRecord, VectorStore


class ChromaVectorStore(VectorStore):
    """Local, persistent ChromaDB vector store.

    Stores embeddings in a local directory on disk. Supports scoped queries
    using repository metadata filters to guarantee multi-tenant repository isolation.
    """

    def __init__(
        self,
        persist_directory: str = "data/chroma",
        collection_name: str = "grillme_code_chunks",
    ) -> None:
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self._client: Any = None
        self._collection: Any = None

    def _get_collection(self) -> Any:
        """Initialize and return the persistent Chroma collection."""
        if self._collection is None:
            try:
                persist_path = Path(self.persist_directory)
                persist_path.mkdir(parents=True, exist_ok=True)

                self._client = chromadb.PersistentClient(path=str(persist_path.resolve()))
                self._collection = self._client.get_or_create_collection(
                    name=self.collection_name,
                    metadata={"hnsw:space": "cosine"},
                )
            except Exception as exc:
                raise VectorStoreError(
                    f"Failed to initialize ChromaDB collection '{self.collection_name}': {exc}"
                ) from exc
        return self._collection

    def upsert(self, records: list[VectorRecord], batch_size: int = 100) -> int:
        """Insert or update vector records in batches."""
        if not records:
            return 0

        collection = self._get_collection()
        total_upserted = 0

        for i in range(0, len(records), batch_size):
            batch = records[i : i + batch_size]
            ids = [r.id for r in batch]
            embeddings: list[Any] = [r.embedding for r in batch]
            documents = [r.document for r in batch]
            metadatas: list[dict[str, Any]] = []

            for r in batch:
                clean_meta: dict[str, Any] = {}
                for k, v in r.metadata.items():
                    if v is not None and isinstance(v, (str, int, float, bool)):
                        clean_meta[k] = v
                    elif v is not None:
                        clean_meta[k] = str(v)
                metadatas.append(clean_meta)

            try:
                collection.upsert(
                    ids=ids,
                    embeddings=embeddings,
                    documents=documents,
                    metadatas=cast(Any, metadatas),
                )
                total_upserted += len(batch)
            except Exception as exc:
                raise VectorStoreError(
                    f"ChromaDB upsert failed on batch starting at index {i}: {exc}"
                ) from exc

        return total_upserted

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[QueryResult]:
        """Perform similarity search with optional metadata scoping."""
        collection = self._get_collection()

        try:
            total_count = collection.count()
            if total_count == 0:
                return []

            effective_k = min(top_k, total_count)

            kwargs: dict[str, Any] = {
                "query_embeddings": [query_embedding],
                "n_results": effective_k,
            }
            if where:
                kwargs["where"] = where

            raw_results = collection.query(**kwargs)

            results: list[QueryResult] = []
            ids_outer = raw_results.get("ids")
            if not ids_outer or len(ids_outer) == 0 or not ids_outer[0]:
                return results

            ids: list[str] = ids_outer[0]
            dist_outer = raw_results.get("distances")
            distances: list[float] = (
                dist_outer[0] if dist_outer and len(dist_outer) > 0 else [0.0] * len(ids)
            )
            doc_outer = raw_results.get("documents")
            documents: list[str] = (
                doc_outer[0] if doc_outer and len(doc_outer) > 0 else [""] * len(ids)
            )
            meta_outer = raw_results.get("metadatas")
            metadatas: list[dict[str, Any]] = (
                meta_outer[0] if meta_outer and len(meta_outer) > 0 else [{}] * len(ids)
            )

            for chunk_id, dist, doc, meta in zip(
                ids, distances, documents, metadatas, strict=False
            ):
                # Cosine distance in Chroma is 1 - cos(theta) in [0, 2]
                dist_val = float(dist)
                score_val = max(0.0, min(1.0, 1.0 - (dist_val / 2.0)))

                meta_dict = meta if isinstance(meta, dict) else {}
                raw_symbol = str(meta_dict.get("symbol_name", "")).strip()
                symbol_name = raw_symbol if raw_symbol else None

                raw_start = meta_dict.get("start_line")
                start_line = (
                    int(raw_start) if raw_start is not None and int(raw_start) > 0 else None
                )
                raw_end = meta_dict.get("end_line")
                end_line = int(raw_end) if raw_end is not None and int(raw_end) > 0 else None

                results.append(
                    QueryResult(
                        chunk_id=chunk_id,
                        repo_id=str(meta_dict.get("repo_id", "")),
                        file_path=str(meta_dict.get("file_path", "")),
                        language=str(meta_dict.get("language", "")),
                        chunk_type=str(meta_dict.get("chunk_type", "text_block")),
                        symbol_name=symbol_name,
                        start_line=start_line,
                        end_line=end_line,
                        content=doc,
                        distance=round(dist_val, 6),
                        score=round(score_val, 6),
                        metadata=meta_dict,
                    )
                )

            return results
        except Exception as exc:
            raise VectorStoreError(f"ChromaDB query failed: {exc}") from exc

    def delete_by_repo(self, repo_id: str) -> int:
        """Delete all chunks belonging to the given repository."""
        collection = self._get_collection()
        normalized_repo = repo_id.strip().lower()

        try:
            existing = collection.get(where={"repo_id": normalized_repo})
            count = len(existing["ids"]) if existing and "ids" in existing else 0

            if count > 0:
                collection.delete(where={"repo_id": normalized_repo})

            return count
        except Exception as exc:
            raise VectorStoreError(f"ChromaDB deletion failed for repo '{repo_id}': {exc}") from exc

    def get_repo_chunk_ids(self, repo_id: str) -> list[str]:
        """Return all chunk IDs currently stored for a specific repository."""
        collection = self._get_collection()
        normalized_repo = repo_id.strip().lower()
        try:
            existing = collection.get(where={"repo_id": normalized_repo})
            ids = existing.get("ids") if existing else None
            return list(ids) if ids else []
        except Exception as exc:
            raise VectorStoreError(
                f"ChromaDB chunk ID lookup failed for repo '{repo_id}': {exc}"
            ) from exc

    def delete_chunk_ids(self, repo_id: str, chunk_ids: list[str]) -> int:
        """Delete specific chunk IDs scoped strictly to a repository."""
        if not chunk_ids:
            return 0
        collection = self._get_collection()
        normalized_repo = repo_id.strip().lower()
        try:
            collection.delete(ids=chunk_ids, where={"repo_id": normalized_repo})
            return len(chunk_ids)
        except Exception as exc:
            raise VectorStoreError(
                f"ChromaDB deletion failed for {len(chunk_ids)} chunks in repo '{repo_id}': {exc}"
            ) from exc

    def count(self, repo_id: str | None = None) -> int:
        """Count total vectors or vectors for a specific repository."""
        collection = self._get_collection()
        try:
            if repo_id is None:
                return int(collection.count())

            normalized_repo = repo_id.strip().lower()
            existing = collection.get(where={"repo_id": normalized_repo})
            return len(existing["ids"]) if existing and "ids" in existing else 0
        except Exception as exc:
            raise VectorStoreError(f"ChromaDB count failed: {exc}") from exc

    def is_repo_indexed(self, repo_id: str) -> bool:
        """Check whether at least one chunk exists for the given repository."""
        collection = self._get_collection()
        normalized_repo = repo_id.strip().lower()
        try:
            existing = collection.get(where={"repo_id": normalized_repo}, limit=1)
            ids = existing.get("ids") if existing else None
            return bool(ids and len(ids) > 0)
        except Exception as exc:
            raise VectorStoreError(
                f"ChromaDB index check failed for repo '{repo_id}': {exc}"
            ) from exc

    def get_repo_languages(self, repo_id: str) -> list[str]:
        """Return unique languages detected across a repository's chunks."""
        collection = self._get_collection()
        normalized_repo = repo_id.strip().lower()
        try:
            existing = collection.get(where={"repo_id": normalized_repo}, include=["metadatas"])
            if not existing or not existing.get("metadatas"):
                return []

            metas = existing["metadatas"]
            languages: set[str] = set()
            for meta in metas:
                if isinstance(meta, dict) and "language" in meta and meta["language"]:
                    languages.add(str(meta["language"]))
            return sorted(languages)
        except Exception as exc:
            raise VectorStoreError(
                f"ChromaDB language lookup failed for repo '{repo_id}': {exc}"
            ) from exc

    def get_repo_metadata_summary(self, repo_id: str) -> dict[str, Any]:
        """Return indexed version hashes, commit SHAs, and file paths from Chroma metadata."""
        import hashlib

        collection = self._get_collection()
        normalized_repo = repo_id.strip().lower()
        try:
            existing = collection.get(where={"repo_id": normalized_repo}, include=["metadatas"])
            ids = sorted(existing.get("ids") or []) if existing else []
            metas = (existing.get("metadatas") or []) if existing else []

            content_hashes: set[str] = set()
            commit_shas: set[str] = set()
            file_paths: set[str] = set()
            stored_fingerprints: set[str] = set()

            for meta in metas:
                if not isinstance(meta, dict):
                    continue
                if meta.get("repo_content_hash"):
                    content_hashes.add(str(meta["repo_content_hash"]))
                if meta.get("commit_sha"):
                    commit_shas.add(str(meta["commit_sha"]))
                if meta.get("file_path"):
                    file_paths.add(str(meta["file_path"]))
                if meta.get("index_fingerprint"):
                    stored_fingerprints.add(str(meta["index_fingerprint"]))

            if len(stored_fingerprints) == 1:
                fingerprint: str | None = next(iter(stored_fingerprints))
            elif ids:
                fingerprint = hashlib.sha256(",".join(ids).encode("utf-8")).hexdigest()
            else:
                fingerprint = None

            return {
                "repo_id": normalized_repo,
                "chunk_count": len(ids),
                "index_fingerprint": fingerprint,
                "content_hashes": sorted(content_hashes),
                "commit_shas": sorted(commit_shas),
                "file_paths": sorted(file_paths),
            }
        except Exception as exc:
            raise VectorStoreError(
                f"ChromaDB metadata summary failed for repo '{repo_id}': {exc}"
            ) from exc

    def get_chunks_by_file_paths(self, repo_id: str, file_paths: list[str]) -> list[QueryResult]:
        """Fetch stored chunks matching exact file_path metadata within a repository."""
        clean_paths = [p.replace("\\", "/").lstrip("./") for p in file_paths if p and p.strip()]
        if not clean_paths:
            return []

        collection = self._get_collection()
        normalized_repo = repo_id.strip().lower()
        try:
            where_clause: dict[str, Any] = {
                "$and": [
                    {"repo_id": normalized_repo},
                    {"file_path": {"$in": clean_paths}},
                ]
            }
            existing = collection.get(
                where=cast(Any, where_clause),
                include=["documents", "metadatas"],
            )
            ids = (existing.get("ids") or []) if existing else []
            docs = (existing.get("documents") or []) if existing else []
            metas = (existing.get("metadatas") or []) if existing else []

            results: list[QueryResult] = []
            for chunk_id, doc, meta in zip(ids, docs, metas, strict=False):
                m = meta if isinstance(meta, dict) else {}
                sym_raw = m.get("symbol_name")
                start_raw = m.get("start_line")
                end_raw = m.get("end_line")
                results.append(
                    QueryResult(
                        chunk_id=str(chunk_id),
                        repo_id=str(m.get("repo_id", normalized_repo)),
                        file_path=str(m.get("file_path", "unknown")),
                        language=str(m.get("language", "text")),
                        chunk_type=str(m.get("chunk_type", "text_block")),
                        symbol_name=str(sym_raw) if sym_raw else None,
                        start_line=(
                            int(start_raw)
                            if isinstance(start_raw, (int, float)) and start_raw > 0
                            else None
                        ),
                        end_line=(
                            int(end_raw)
                            if isinstance(end_raw, (int, float)) and end_raw > 0
                            else None
                        ),
                        content=str(doc or ""),
                        distance=0.15,
                        score=0.85,
                        metadata=dict(m),
                    )
                )
            return results
        except Exception:
            return []
