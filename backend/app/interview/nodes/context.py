"""Context retrieval node for the GrillMe LangGraph interview state machine."""

import logging
from typing import Any

from langchain_core.runnables.config import RunnableConfig

from backend.app.interview.state import (
    InterviewState,
    TurnContextChunk,
    now_iso,
)
from backend.app.rag.exceptions import RepositoryNotIndexedError
from backend.app.rag.models import SearchRequest
from backend.app.rag.services.retrieval_service import RetrievalService

logger = logging.getLogger(__name__)

DEFAULT_TOPIC_SEQUENCE: list[str] = [
    "Core Architecture & Module Boundaries",
    "Data Models & State Management",
    "Error Handling & Defensive Programming",
    "Concurrency & Asynchronous Workflows",
    "Dependency Management & System Interfaces",
]


def node_retrieve_context(
    state: InterviewState,
    config: RunnableConfig | None = None,
    retrieval_service: RetrievalService | None = None,
) -> dict[str, Any]:
    """Retrieve repository context chunks relevant to the current interview turn topic.

    Uses the existing Phase 2 RetrievalService strictly scoped to state['repo_id'].
    Gracefully handles empty indexes, missing embeddings, or zero search results without
    raising uncaught errors to the graph caller.
    """
    raw_repo_id = state["repo_id"]
    try:
        canonical_repo_id = RetrievalService.resolve_repo_id(raw_repo_id)
    except Exception:
        canonical_repo_id = raw_repo_id.lower().strip()

    # Determine topic for this turn
    turn_idx = state.get("current_turn", 0)
    topic = state.get("current_topic")
    if not topic or not topic.strip():
        seq_idx = turn_idx % len(DEFAULT_TOPIC_SEQUENCE)
        topic = DEFAULT_TOPIC_SEQUENCE[seq_idx]

    # Resolve retrieval service instance from config overrides or injected default
    active_service = retrieval_service
    if config:
        cfg_service = config.get("configurable", {}).get("retrieval_service")
        if isinstance(cfg_service, RetrievalService):
            active_service = cfg_service

    chunks: list[dict[str, Any]] = []
    if active_service is not None:
        search_query = f"{topic} architecture implementation"
        try:
            search_req = SearchRequest(
                repo_id=canonical_repo_id,
                query=search_query,
                top_k=5,
            )
            search_res = active_service.search(search_req)
            for res in search_res.results:
                chunk_dict: TurnContextChunk = {
                    "file_path": res.file_path,
                    "start_line": res.start_line or 1,
                    "end_line": res.end_line or 1,
                    "symbol_name": res.symbol_name,
                    "content": res.content,
                    "language": res.language,
                    "score": res.score,
                }
                chunks.append(dict(chunk_dict))
        except RepositoryNotIndexedError:
            logger.warning(
                "Repository '%s' is not indexed in ChromaDB; proceeding with fallback context.",
                canonical_repo_id,
            )
        except Exception as exc:
            logger.warning(
                "Context retrieval error for '%s' (%s): %s; using fallback.",
                canonical_repo_id,
                topic,
                exc,
            )

    return {
        "repo_id": canonical_repo_id,
        "current_topic": topic,
        "current_context": chunks,
        "status": "in_progress",
        "updated_at": now_iso(),
    }
