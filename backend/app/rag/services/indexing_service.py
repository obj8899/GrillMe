"""Service for transforming structured code chunks into indexed vector records."""

import hashlib
import time

from backend.app.core.config import settings
from backend.app.ingestion.models import CodeChunk, IngestionResponse
from backend.app.ingestion.pipeline import IngestionPipeline
from backend.app.rag.embeddings.base import BaseEmbeddingProvider
from backend.app.rag.models import IndexResponse
from backend.app.rag.vector_store.base import VectorRecord, VectorStore
from backend.app.rag.vector_store.id_generator import generate_deterministic_chunk_id


class IndexingService:
    """Manages chunk vectorization, ID assignment, and vector store indexing."""

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_provider: BaseEmbeddingProvider,
        batch_size: int = settings.embedding_batch_size,
    ) -> None:
        self.vector_store = vector_store
        self.embedding_provider = embedding_provider
        self.batch_size = batch_size

    def index_chunks(
        self,
        repo_id: str,
        chunks: list[CodeChunk],
        force_reindex: bool = False,
        commit_sha: str | None = None,
        content_hash: str | None = None,
    ) -> IndexResponse:
        """Vectorize and store code chunks with deterministic identifiers and version metadata.

        Args:
            repo_id: Canonical repository identifier (e.g. 'owner/repo').
            chunks: List of structured CodeChunk instances from ingestion.
            force_reindex: If True, clear existing chunks for this repo before indexing.
            commit_sha: Optional commit SHA associated with this indexed revision.
            content_hash: Optional repository content hash tying vectors to a knowledge profile.

        Returns:
            IndexResponse detailing total chunks indexed and elapsed duration.
        """
        start_time = time.perf_counter()
        normalized_repo = repo_id.strip().lower()

        if not chunks:
            if force_reindex:
                self.vector_store.delete_by_repo(normalized_repo)
            return IndexResponse(
                repo_id=normalized_repo,
                status="success",
                chunks_indexed=0,
                chunks_skipped=0,
                stale_chunks_purged=0,
                duration_ms=0.0,
            )

        # Build embedding payloads with file and symbol context for higher retrieval fidelity
        texts_to_embed: list[str] = []
        chunk_ids: list[str] = []
        metadatas: list[dict[str, object]] = []

        for chunk in chunks:
            cid = generate_deterministic_chunk_id(normalized_repo, chunk)
            chunk_ids.append(cid)

            # Context-augmented text for vector representation
            symbol_part = f" [{chunk.chunk_type}: {chunk.symbol_name}]" if chunk.symbol_name else ""
            embed_text = f"File: {chunk.file_path}{symbol_part}\n\n{chunk.content}"
            texts_to_embed.append(embed_text)

            meta: dict[str, object] = {
                "repo_id": normalized_repo,
                "repo_url": chunk.repo_url,
                "file_path": chunk.file_path,
                "language": chunk.language.lower(),
                "chunk_type": chunk.chunk_type,
                "symbol_name": chunk.symbol_name or "",
                "start_line": chunk.start_line if chunk.start_line is not None else 0,
                "end_line": chunk.end_line if chunk.end_line is not None else 0,
                "chunk_index": chunk.chunk_index,
            }
            if commit_sha:
                meta["commit_sha"] = commit_sha
            if content_hash:
                meta["repo_content_hash"] = content_hash
            metadatas.append(meta)

        index_fingerprint = hashlib.sha256(",".join(sorted(chunk_ids)).encode("utf-8")).hexdigest()
        for meta in metadatas:
            meta["index_fingerprint"] = index_fingerprint

        # Generate embeddings in batches BEFORE any database mutation.
        # If embedding fails, previous vector store state remains completely intact.
        all_embeddings: list[list[float]] = []
        for i in range(0, len(texts_to_embed), self.batch_size):
            batch = texts_to_embed[i : i + self.batch_size]
            batch_vecs = self.embedding_provider.embed_batch(batch)
            all_embeddings.extend(batch_vecs)

        # Construct records for vector store
        records: list[VectorRecord] = []
        for cid, emb, chunk, meta in zip(
            chunk_ids, all_embeddings, chunks, metadatas, strict=False
        ):
            records.append(
                VectorRecord(
                    id=cid,
                    embedding=emb,
                    document=chunk.content,
                    metadata=meta,
                )
            )

        purged_count = 0
        if force_reindex:
            self.vector_store.delete_by_repo(normalized_repo)
            upserted_count = self.vector_store.upsert(records)
        else:
            # Query existing chunk IDs for this repository to perform stale-vector reconciliation
            existing_ids = set(self.vector_store.get_repo_chunk_ids(normalized_repo))

            # Upsert current chunks (overwriting unchanged IDs and inserting new ones)
            upserted_count = self.vector_store.upsert(records)

            # Reconcile: delete any chunk IDs that existed previously but are no longer present
            current_ids = set(chunk_ids)
            stale_ids = list(existing_ids - current_ids)
            if stale_ids:
                purged_count = self.vector_store.delete_chunk_ids(normalized_repo, stale_ids)

        duration_ms = round((time.perf_counter() - start_time) * 1000, 2)

        return IndexResponse(
            repo_id=normalized_repo,
            status="success",
            chunks_indexed=upserted_count,
            chunks_skipped=len(chunks) - upserted_count,
            stale_chunks_purged=purged_count,
            duration_ms=duration_ms,
            index_fingerprint=index_fingerprint,
        )

    async def index_repository_with_chunks(
        self,
        repo_url: str,
        force_reindex: bool = False,
        pipeline: IngestionPipeline | None = None,
    ) -> tuple[IndexResponse, IngestionResponse, list[CodeChunk]]:
        """Ingest repository, index chunks, and return parsed CodeChunks for profile synthesis."""
        active_pipeline = pipeline or IngestionPipeline()
        ingest_resp, chunks = await active_pipeline.ingest_url(repo_url)
        canonical_repo_id = ingest_resp.repository.full_name.lower()

        index_resp = self.index_chunks(
            repo_id=canonical_repo_id,
            chunks=chunks,
            force_reindex=force_reindex,
            commit_sha=ingest_resp.repository.commit_sha,
        )
        return index_resp, ingest_resp, chunks

    async def index_repository(
        self,
        repo_url: str,
        force_reindex: bool = False,
        pipeline: IngestionPipeline | None = None,
    ) -> tuple[IndexResponse, IngestionResponse]:
        """Ingest repository from URL and index chunks into vector store."""
        index_resp, ingest_resp, _ = await self.index_repository_with_chunks(
            repo_url=repo_url,
            force_reindex=force_reindex,
            pipeline=pipeline,
        )
        return index_resp, ingest_resp
