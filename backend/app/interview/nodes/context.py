"""Context retrieval node for the GrillMe LangGraph interview state machine."""

import logging
from typing import Any

from langchain_core.runnables.config import RunnableConfig

from backend.app.intelligence.blueprint import InterviewBlueprint
from backend.app.intelligence.memory import ConversationMemoryController
from backend.app.intelligence.progression import AdaptiveProgressionController
from backend.app.interview.state import (
    InterviewState,
    TurnContextChunk,
    now_iso,
)
from backend.app.rag.evidence_selection import select_diverse_evidence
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

    When an InterviewBlueprint is present in state, delegates topic, stage, and RAG query
    planning to AdaptiveProgressionController and updates ConversationMemoryController.
    Otherwise preserves legacy DEFAULT_TOPIC_SEQUENCE fallback behavior.
    """
    raw_repo_id = state["repo_id"]
    try:
        canonical_repo_id = RetrievalService.resolve_repo_id(raw_repo_id)
    except Exception:
        canonical_repo_id = raw_repo_id.lower().strip()

    turn_idx = state.get("current_turn", 0)
    max_turns = state.get("max_turns", 5)
    follow_up_count = state.get("follow_up_count", 0)
    max_follow_ups = state.get("max_follow_ups", 2)

    raw_blueprint = state.get("blueprint")
    raw_memory = state.get("memory")

    updated_memory: dict[str, Any] | None = raw_memory if isinstance(raw_memory, dict) else None
    interview_stage: str | None = state.get("interview_stage")
    current_plan: dict[str, Any] | None = state.get("current_plan")
    topic = state.get("current_topic")
    search_query = ""

    if isinstance(raw_blueprint, dict) and raw_blueprint:
        try:
            blueprint = InterviewBlueprint.model_validate(raw_blueprint)
            if isinstance(raw_memory, dict) and raw_memory:
                memory = ConversationMemoryController.from_dict(raw_memory)
            else:
                memory = ConversationMemoryController.initialize(
                    blueprint, initial_topic=topic
                )

            planner = AdaptiveProgressionController()
            decision = planner.plan_next_step(
                blueprint=blueprint,
                memory=memory,
                turn_index=turn_idx,
                max_turns=max_turns,
                follow_up_count=follow_up_count,
                max_follow_ups=max_follow_ups,
                preferred_initial_topic=topic,
            )
            memory.record_question_planned(
                stage=decision.stage,
                concept_id=decision.concept_id,
                topic=decision.topic,
                objective=decision.objective,
                angle=decision.angle.value,
                target_modules=decision.target_modules,
                revisit_reason=decision.revisit_reason,
                turn_index=turn_idx,
            )
            topic = decision.topic
            search_query = decision.rag_query
            interview_stage = decision.stage.value
            current_plan = decision.model_dump(mode="json")
            updated_memory = memory.to_dict()
        except Exception as exc:
            logger.warning(
                "Adaptive blueprint planning failed for '%s'; falling back to topic sequence: %s",
                canonical_repo_id,
                exc,
            )

    if not topic or not topic.strip():
        seq_idx = turn_idx % len(DEFAULT_TOPIC_SEQUENCE)
        topic = DEFAULT_TOPIC_SEQUENCE[seq_idx]

    if not search_query:
        search_query = f"{topic} architecture implementation"

    # Resolve retrieval service instance from config overrides or injected default
    active_service = retrieval_service
    if config:
        cfg_service = config.get("configurable", {}).get("retrieval_service")
        if isinstance(cfg_service, RetrievalService):
            active_service = cfg_service

    chunks: list[dict[str, Any]] = []
    version_drift_detected = False
    pinned_version = state.get("indexed_version") or {}
    pinned_fp = (
        pinned_version.get("index_fingerprint") if isinstance(pinned_version, dict) else None
    )
    pinned_hash = (
        pinned_version.get("content_hash") if isinstance(pinned_version, dict) else None
    )

    if active_service is not None:
        # Detect repository reindexing mid-session
        vector_store = getattr(active_service, "vector_store", None)
        if (pinned_fp or pinned_hash) and vector_store is not None:
            try:
                summary = vector_store.get_repo_metadata_summary(canonical_repo_id)
                if isinstance(summary, dict):
                    curr_fp = summary.get("index_fingerprint")
                    curr_hashes = summary.get("content_hashes") or []
                    fp_conflict = bool(pinned_fp and curr_fp and str(curr_fp) != str(pinned_fp))
                    hash_conflict = bool(
                        pinned_hash and curr_hashes and str(pinned_hash) not in curr_hashes
                    )
                    if fp_conflict or hash_conflict:
                        version_drift_detected = True
                        logger.warning(
                            "Detected repository reindex during active interview for '%s'. "
                            "Excluding incompatible chunks.",
                            canonical_repo_id,
                        )
            except Exception:
                pass

        try:
            plan_stage = (
                str(current_plan.get("stage"))
                if isinstance(current_plan, dict) and current_plan.get("stage")
                else interview_stage
            )
            plan_angle = (
                str(current_plan.get("angle"))
                if isinstance(current_plan, dict) and current_plan.get("angle")
                else None
            )
            plan_targets = (
                [str(m) for m in (current_plan.get("target_modules") or []) if m]
                if isinstance(current_plan, dict)
                else []
            )

            search_req = SearchRequest(
                repo_id=canonical_repo_id,
                query=search_query,
                top_k=12,
            )
            search_res = active_service.search(search_req)
            candidate_results = list(search_res.results)
            if plan_targets and hasattr(active_service, "fetch_by_file_paths"):
                targeted = active_service.fetch_by_file_paths(canonical_repo_id, plan_targets[:4])
                if isinstance(targeted, list) and targeted:
                    candidate_results.extend(targeted)

            filtered_results: list[Any] = []
            for res in candidate_results:
                res_meta = getattr(res, "metadata", None)
                if version_drift_detected:
                    if isinstance(res_meta, dict):
                        res_fp = res_meta.get("index_fingerprint")
                        res_hash = res_meta.get("repo_content_hash")
                        matches_pinned = (
                            (pinned_fp and res_fp and str(res_fp) == str(pinned_fp))
                            or (pinned_hash and res_hash and str(res_hash) == str(pinned_hash))
                        )
                        if not matches_pinned:
                            continue
                    else:
                        continue
                filtered_results.append(res)

            selected_results = select_diverse_evidence(
                filtered_results,
                query_text=search_query,
                stage=plan_stage,
                investigation_angle=plan_angle,
                target_modules=plan_targets,
                max_results=5,
            )

            for res in selected_results:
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

    if version_drift_detected and not chunks:
        # Prefer prior version-pinned chunks captured before reindexing when available
        target_mods = (
            set(current_plan.get("target_modules") or [])
            if isinstance(current_plan, dict)
            else set()
        )
        seen_pinned: set[tuple[str, str | None]] = set()
        for prev_turn in state.get("turns", []):
            for prev_chunk in prev_turn.get("context_chunks", []) or []:
                fp = str(prev_chunk.get("file_path") or "")
                sym = prev_chunk.get("symbol_name")
                if target_mods and fp not in target_mods:
                    continue
                if (fp, sym) not in seen_pinned:
                    seen_pinned.add((fp, sym))
                    chunks.append(dict(prev_chunk))
        if isinstance(current_plan, dict):
            current_plan = {**current_plan, "version_drift_detected": True}

    result: dict[str, Any] = {
        "repo_id": canonical_repo_id,
        "current_topic": topic,
        "current_context": chunks,
        "status": "in_progress",
        "updated_at": now_iso(),
    }
    if updated_memory is not None:
        result["memory"] = updated_memory
    if interview_stage is not None:
        result["interview_stage"] = interview_stage
    if current_plan is not None:
        result["current_plan"] = current_plan

    return result
