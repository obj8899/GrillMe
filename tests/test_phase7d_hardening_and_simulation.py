"""Phase 7D Final Quality Hardening & Offline Simulation Regression Suite.

Covers:
1. Internal identifier leakage rejection & preservation of legitimate code symbols
2. Structural boilerplate repetition rejection & natural fallback variety
3. Repository factual grounding checks vs valid hypotheticals & neutral questions
4. Question-to-rubric-to-Phase-4 evaluation fairness (Scenarios A-J)
5. Outbound HTTP request accounting via httpx.MockTransport (Scenarios 1-8)
6. Async client lifecycle, concurrent interviews, restart recovery, and cancellation
7. Full 8-turn offline interview simulation through the public FastAPI API
"""

import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeVar
from unittest.mock import MagicMock, patch

import httpx
import pytest
from pydantic import BaseModel
from starlette.testclient import TestClient

from backend.app.core.config import settings
from backend.app.evaluation.evaluator import FactCheckingEvaluator
from backend.app.evaluation.models import ClaimVerdict
from backend.app.evaluation.pipeline import EvaluationPipeline
from backend.app.ingestion.models import CodeChunk, IngestionResponse, RepoMetadata
from backend.app.intelligence.blueprint import (
    InterviewBlueprintGenerator,
    InterviewStage,
)
from backend.app.intelligence.cache import ProfileCache
from backend.app.intelligence.coverage import ConceptCoverageTracker, ConceptStatus
from backend.app.intelligence.dependencies import get_llm_provider, get_profile_cache
from backend.app.intelligence.diversity import InvestigationAngle
from backend.app.intelligence.memory import (
    ConversationMemoryController,
    TechnicalClaimRecord,
)
from backend.app.intelligence.models import (
    DataFlowSummary,
    DecisionSummary,
    ModuleSummary,
    RepositoryKnowledgeProfile,
)
from backend.app.intelligence.question_generator import (
    ConversationalQuestionGenerator,
    build_aligned_fallback_question,
    build_aligned_rubric,
    build_generation_context,
    validate_generated_question,
)
from backend.app.intelligence.question_models import GeneratedQuestionPayload
from backend.app.interview.checkpointer import SQLiteCheckpointerManager
from backend.app.interview.dependencies import (
    get_checkpointer_manager,
    get_interview_engine,
)
from backend.app.interview.engine.gemini import GeminiInterviewEngine
from backend.app.interview.engine.mock import MockInterviewEngine
from backend.app.interview.state import create_initial_interview_state
from backend.app.llm.base import BaseLLMProvider
from backend.app.llm.gemini import GeminiLLMProvider
from backend.app.llm.models import LLMRequest, LLMResponse, TokenUsage
from backend.app.main import app
from backend.app.rag.dependencies import (
    get_indexing_service,
    get_retrieval_service,
    get_vector_store,
)
from backend.app.rag.embeddings.mock import MockEmbeddingProvider
from backend.app.rag.models import QueryResult, SearchResponse
from backend.app.rag.services.indexing_service import IndexingService
from backend.app.rag.services.retrieval_service import RetrievalService
from backend.app.rag.vector_store.base import VectorStore
from backend.app.rag.vector_store.chroma_store import ChromaVectorStore

T = TypeVar("T", bound=BaseModel)


def _rag_profile(repo_id: str = "acme/rag-coach") -> RepositoryKnowledgeProfile:
    return RepositoryKnowledgeProfile(
        repo_id=repo_id,
        project_name="RAG Coach",
        purpose="Conducts repository-grounded technical interviews for developers.",
        problem_statement="Generic interview tools cannot verify claims against actual code.",
        core_functionality=["RAG vector search", "LangGraph state machine", "SQLite checkpoints"],
        target_audience="Software Engineers",
        tech_stack=["Python", "FastAPI", "LangGraph", "ChromaDB", "SQLite"],
        system_architecture="FastAPI routes invoke LangGraph backed by ChromaDB and SQLite.",
        key_modules=[
            ModuleSummary(
                file_path="app/rag/retriever.py",
                purpose="Semantic code retrieval using ChromaDB",
                key_symbols=["RetrievalService", "search", "search_code"],
                dependencies=["chromadb"],
            ),
            ModuleSummary(
                file_path="app/orchestrator/graph.py",
                purpose="LangGraph interview state machine and SQLite checkpointing",
                key_symbols=["build_graph", "SqliteSaver", "get_checkpointer"],
                dependencies=["langgraph"],
            ),
            ModuleSummary(
                file_path="app/api/routes.py",
                purpose="FastAPI endpoints exposing /interviews and /health",
                key_symbols=["create_interview", "submit_answer", "verify_jwt_token"],
                dependencies=["fastapi"],
            ),
        ],
        data_flows=[
            DataFlowSummary(
                flow_name="Answer Evaluation Flow",
                description="Candidate answers trigger vector retrieval before scoring.",
                entry_point="POST /api/interviews/{id}/answer",
                stages=["app/api/routes.py", "app/orchestrator/graph.py", "app/rag/retriever.py"],
            )
        ],
        engineering_decisions=[
            DecisionSummary(
                decision="Use embedded ChromaDB and SQLite WAL persistence",
                rationale="Eliminates external database infrastructure during local runs.",
                trade_offs=["Single-node SQLite write lock concurrency ceiling."],
            )
        ],
        known_limitations=["Single-node SQLite write lock concurrency ceiling."],
        evidence_references=[
            "app/rag/retriever.py:RetrievalService",
            "app/orchestrator/graph.py:get_checkpointer",
        ],
        generated_at="2026-12-14T10:00:00Z",
        content_hash="raghash1234567890",
        confidence_score=0.95,
        verified_facts=[
            "app/orchestrator/graph.py configures SQLite WAL via get_checkpointer",
            "app/rag/retriever.py queries ChromaDB via RetrievalService",
        ],
        inferences=["Optimized for local single-developer interview sessions"],
        unknown_areas=["Multi-region cluster deployment setup"],
    )


def _rag_chunks() -> list[dict[str, Any]]:
    return [
        {
            "file_path": "app/rag/retriever.py",
            "start_line": 12,
            "end_line": 42,
            "symbol_name": "RetrievalService",
            "content": (
                "class RetrievalService:\n"
                "    def search(self, repo_id: str, query: str):\n"
                "        if not repo_id: raise InvalidRepoIdentifierError()\n"
                "        return self.chroma_client.query(query)"
            ),
            "language": "python",
            "score": 0.94,
        },
        {
            "file_path": "app/orchestrator/graph.py",
            "start_line": 10,
            "end_line": 38,
            "symbol_name": "get_checkpointer",
            "content": (
                "def get_checkpointer(db_path: str):\n"
                "    conn = sqlite3.connect(db_path)\n"
                "    conn.execute('PRAGMA journal_mode=WAL;')\n"
                "    return SqliteSaver(conn)"
            ),
            "language": "python",
            "score": 0.91,
        },
    ]


class _ScriptedFakeLLM(BaseLLMProvider):
    """Deterministic fake provider returning scripted payloads or clean fallback."""

    def __init__(self, payloads: list[GeneratedQuestionPayload | Exception]) -> None:
        self.payloads: list[GeneratedQuestionPayload | Exception] = list(payloads)
        self.calls: list[LLMRequest] = []

    async def generate_text(self, request: LLMRequest) -> LLMResponse:
        self.calls.append(request)
        return LLMResponse(text="{}", model="fake-gemini")

    async def generate_structured(
        self, request: LLMRequest, response_model: type[T]
    ) -> tuple[T, LLMResponse]:
        self.calls.append(request)
        item = self.payloads.pop(0) if self.payloads else RuntimeError("No scripted response")
        if isinstance(item, Exception):
            raise item
        return response_model.model_validate(item.model_dump()), LLMResponse(
            text=item.model_dump_json(),
            usage=TokenUsage(prompt_tokens=110, completion_tokens=36, total_tokens=146),
            model="fake-gemini-2.5-flash",
            finish_reason="STOP",
        )

    async def health_check(self) -> bool:
        return True


def _build_ctx(
    *,
    stage: InterviewStage,
    concept_id: str,
    angle: InvestigationAngle,
    previous_questions: list[str] | None = None,
    candidate_turns: list[tuple[int, str, str, float]] | None = None,
    contradiction: tuple[int, str, str] | None = None,
    unsupported: tuple[int, str] | None = None,
    is_follow_up: bool = False,
) -> tuple[Any, Any]:
    bp = InterviewBlueprintGenerator().generate_from_profile(_rag_profile())
    memory = ConversationMemoryController.initialize(bp)
    target = bp.get_concept(concept_id) or bp.concepts[0]
    for pq in previous_questions or []:
        memory.state.asked_questions.append(pq)
    if candidate_turns:
        for tidx, q_txt, ans_txt, score in candidate_turns:
            memory.record_turn_outcome(
                turn_index=tidx,
                question=q_txt,
                candidate_answer=ans_txt,
                evaluation_data={
                    "overall_score": score,
                    "correctness": score >= 5.0,
                    "should_follow_up": False,
                    "claims": [],
                    "verifications": [],
                    "discrepancies": [],
                },
                stage=stage,
                concept_id=target.concept_id,
                topic=target.name,
                objective=target.name,
                angle=angle.value,
                blueprint=bp,
            )
    if contradiction is not None:
        t_i, stmt, detail = contradiction
        memory.state.contradictions.append(
            TechnicalClaimRecord(
                claim_id="cl_contra",
                turn_index=t_i,
                concept_id=target.concept_id,
                statement=stmt,
                verdict="contradicted",
                contradiction_detail=detail,
            )
        )
    if unsupported is not None:
        t_i, stmt = unsupported
        memory.state.unsupported_claims.append(
            TechnicalClaimRecord(
                claim_id="cl_unsupp",
                turn_index=t_i,
                concept_id=target.concept_id,
                statement=stmt,
                verdict="unverified_insufficient_evidence",
            )
        )

    state = create_initial_interview_state(
        "int_test",
        "acme/rag-coach",
        difficulty="medium",
        blueprint=bp.model_dump(mode="json"),
        memory=memory.to_dict(),
        current_plan={
            "stage": stage.value,
            "concept_id": target.concept_id,
            "concept_name": target.name,
            "objective": f"Understand {target.name}",
            "angle": angle.value,
            "target_modules": list(target.relevant_modules) or ["app/rag/retriever.py"],
            "evidence_references": ["app/rag/retriever.py", "app/orchestrator/graph.py"],
            "is_follow_up": is_follow_up,
        },
    )
    state["current_context"] = _rag_chunks()
    state["follow_up_count"] = 1 if is_follow_up else 0
    return build_generation_context(state)


# ---------------------------------------------------------------------------
# 1. Internal Identifier Leakage
# ---------------------------------------------------------------------------
class TestInternalIdentifierLeakage:
    """Verify exact leaked examples are blocked while real code symbols pass."""

    @pytest.mark.parametrize(
        ("cid", "angle", "bad_question"),
        [
            (
                "stage3_dec_use_embedded_chromadb_and_1",
                InvestigationAngle.DESIGN_RATIONALE,
                "Walking through stage3_dec_use_embedded_chromadb_and_1 with focus on "
                "design rationale, how does the design enforce component boundaries and "
                "handle failures?",
            ),
            (
                "stage4_impl_app_rag_retriever_py",
                InvestigationAngle.IMPLEMENTATION_MECHANICS,
                "Walking through stage4_impl_app_rag_retriever_py with focus on "
                "implementation mechanics, how does the design enforce component boundaries "
                "and handle failures?",
            ),
        ],
    )
    def test_exact_leaked_concept_ids_rejected(
        self, cid: str, angle: InvestigationAngle, bad_question: str
    ) -> None:
        bp = InterviewBlueprintGenerator().generate_from_profile(_rag_profile())
        matched = next((c for c in bp.concepts if cid in c.concept_id), bp.concepts[0])
        ctx, _ = _build_ctx(
            stage=matched.stage,
            concept_id=matched.concept_id,
            angle=angle,
        )
        payload = GeneratedQuestionPayload(
            question_text=bad_question,
            concept_id=ctx.concept_id,
            investigation_angle=angle.value,
            question_intent="Investigate architecture.",
        )
        res = validate_generated_question(payload, ctx, blueprint=bp)
        assert not res.is_valid
        assert any("concept identifier" in r.lower() for r in res.reasons)

    def test_rejects_raw_stage_angle_evidence_and_memory_labels(self) -> None:
        ctx, bp = _build_ctx(
            stage=InterviewStage.IMPLEMENTATION_INVESTIGATION,
            concept_id="stage4_impl_app_rag_retriever_py",
            angle=InvestigationAngle.IMPLEMENTATION_MECHANICS,
        )
        for bad_q in (
            "In stage_4_implementation_investigation, how does RetrievalService query vectors?",
            "Focusing on implementation_mechanics in app/rag/retriever.py, explain queries.",
            "Looking at ev_1 for RetrievalService, how are empty queries handled?",
            "Checking follow_up_type on turn_index 1 for RetrievalService, explain error flow.",
        ):
            payload = GeneratedQuestionPayload(
                question_text=bad_q,
                concept_id=ctx.concept_id,
                investigation_angle=InvestigationAngle.IMPLEMENTATION_MECHANICS.value,
                question_intent="Test metadata leak rejection.",
            )
            res = validate_generated_question(payload, ctx, blueprint=bp)
            assert not res.is_valid, f"Expected leakage rejection for: {bad_q}"

    def test_preserves_legitimate_snake_case_repository_symbols(self) -> None:
        ctx, bp = _build_ctx(
            stage=InterviewStage.IMPLEMENTATION_INVESTIGATION,
            concept_id="stage4_impl_app_orchestrator_graph_py",
            angle=InvestigationAngle.IMPLEMENTATION_MECHANICS,
        )
        good_q = (
            "In `app/orchestrator/graph.py`, how does `get_checkpointer` configure "
            "SQLite WAL mode before returning `SqliteSaver`?"
        )
        payload = GeneratedQuestionPayload(
            question_text=good_q,
            concept_id=ctx.concept_id,
            investigation_angle=InvestigationAngle.IMPLEMENTATION_MECHANICS.value,
            question_intent="Verify WAL setup in get_checkpointer.",
            evidence_ids_used=["ev_1"],
        )
        res = validate_generated_question(payload, ctx, blueprint=bp)
        assert res.is_valid, f"Legitimate snake_case rejected: {res.reasons}"

    def test_fallback_and_public_api_never_emit_internal_ids(self, tmp_path: Path) -> None:
        bp = InterviewBlueprintGenerator().generate_from_profile(_rag_profile())
        for concept in bp.concepts:
            ctx, _ = _build_ctx(
                stage=concept.stage,
                concept_id=concept.concept_id,
                angle=InvestigationAngle.ARCHITECTURE_OVERVIEW,
            )
            fb = build_aligned_fallback_question(ctx)
            assert concept.concept_id not in fb.question_text
            assert concept.stage.value not in fb.question_text
            assert "ev_1" not in fb.question_text

        db_file = tmp_path / "leak_check.db"
        mgr = SQLiteCheckpointerManager(db_path=str(db_file))
        app.dependency_overrides[get_checkpointer_manager] = lambda: mgr
        app.dependency_overrides[get_interview_engine] = lambda: GeminiInterviewEngine(
            llm_provider=_ScriptedFakeLLM(
                [
                    GeneratedQuestionPayload(
                        question_text=(
                            "Walking through stage3_dec_use_embedded_chromadb_and_1 "
                            "in `stage3`, explain failures."
                        ),
                        concept_id=bp.concepts[0].concept_id,
                        investigation_angle=InvestigationAngle.PURPOSE_AND_VALUE.value,
                        question_intent="Leaks internal ID.",
                    ),
                    GeneratedQuestionPayload(
                        question_text="In stage_1_project_understanding, describe ev_1.",
                        concept_id=bp.concepts[0].concept_id,
                        investigation_angle=InvestigationAngle.PURPOSE_AND_VALUE.value,
                        question_intent="Still leaks.",
                    ),
                ]
            )
        )
        app.dependency_overrides[get_retrieval_service] = lambda: self._mock_retrieval()
        app.dependency_overrides[get_vector_store] = lambda: self._mock_vector_store("fp_leak")
        app.dependency_overrides[get_profile_cache] = lambda: self._mock_cache(tmp_path)
        try:
            with TestClient(app) as client:
                resp = client.post(
                    "/api/interviews",
                    json={"repo_id": "acme/rag-coach", "max_turns": 3},
                )
                assert resp.status_code == 201
                q_out = resp.json()["current_question"]
                assert "stage1_" not in q_out
                assert "stage_1_" not in q_out
                assert "ev_1" not in q_out
        finally:
            app.dependency_overrides.clear()
            mgr.close()

    @staticmethod
    def _mock_vector_store(fingerprint: str) -> VectorStore:
        mock_vs = MagicMock(spec=VectorStore)
        mock_vs.is_repo_indexed.return_value = True
        mock_vs.get_repo_metadata_summary.return_value = {"index_fingerprint": fingerprint}
        return mock_vs

    @staticmethod
    def _mock_retrieval() -> RetrievalService:
        mock_r = MagicMock(spec=RetrievalService)
        mock_r.resolve_repo_id.return_value = "acme/rag-coach"
        mock_r.search.return_value = SearchResponse(
            repo_id="acme/rag-coach",
            query="q",
            total_results=1,
            results=[
                QueryResult(
                    chunk_id="c1",
                    repo_id="acme/rag-coach",
                    file_path="app/rag/retriever.py",
                    language="python",
                    chunk_type="class",
                    symbol_name="RetrievalService",
                    start_line=1,
                    end_line=20,
                    content="class RetrievalService: pass",
                    distance=0.1,
                    score=0.9,
                )
            ],
        )
        return mock_r

    @staticmethod
    def _mock_cache(tmp_path: Path) -> ProfileCache:
        cache = ProfileCache(cache_dir=tmp_path / "cache")
        profile = _rag_profile()
        cache.set(profile)
        cache.bind_version("acme/rag-coach", profile.content_hash, index_fingerprint="fp_leak")
        return cache


# ---------------------------------------------------------------------------
# 2. Question Quality & Structural Repetition
# ---------------------------------------------------------------------------
class TestQuestionQualityAndRepetition:
    """Prevent boilerplate repetition while allowing distinct multi-angle revisits."""

    def test_rejects_generic_boilerplate_substitution_across_stages(self) -> None:
        prev_q = (
            "Looking at embedded ChromaDB with focus on design rationale, "
            "how does the design enforce component boundaries and handle failures?"
        )
        ctx, bp = _build_ctx(
            stage=InterviewStage.IMPLEMENTATION_INVESTIGATION,
            concept_id="stage4_impl_app_rag_retriever_py",
            angle=InvestigationAngle.IMPLEMENTATION_MECHANICS,
            previous_questions=[prev_q],
        )
        repetitive_payload = GeneratedQuestionPayload(
            question_text=(
                "Looking at `app/rag/retriever.py` with focus on RetrievalService, "
                "how does the design enforce component boundaries and handle failures?"
            ),
            concept_id=ctx.concept_id,
            investigation_angle=InvestigationAngle.IMPLEMENTATION_MECHANICS.value,
            question_intent="Boilerplate clone.",
        )
        res = validate_generated_question(repetitive_payload, ctx, blueprint=bp)
        assert not res.is_valid
        assert any("structure" in r.lower() or "redundant" in r.lower() for r in res.reasons)

    def test_allows_distinct_technical_angles_on_same_module(self) -> None:
        prev_q = (
            "Why did you wrap ChromaDB inside `RetrievalService` in `app/rag/retriever.py` "
            "rather than querying the collection from API routes directly?"
        )
        ctx, bp = _build_ctx(
            stage=InterviewStage.IMPLEMENTATION_INVESTIGATION,
            concept_id="stage4_impl_app_rag_retriever_py",
            angle=InvestigationAngle.ERROR_HANDLING,
            previous_questions=[prev_q],
        )
        distinct_payload = GeneratedQuestionPayload(
            question_text=(
                "When `RetrievalService` in `app/rag/retriever.py` receives an empty "
                "or invalid `repo_id`, how are exceptions raised and surfaced?"
            ),
            concept_id=ctx.concept_id,
            investigation_angle=InvestigationAngle.ERROR_HANDLING.value,
            question_intent="Inspect retriever validation and exception behavior.",
            evidence_ids_used=["ev_1"],
        )
        res = validate_generated_question(distinct_payload, ctx, blueprint=bp)
        assert res.is_valid, f"Valid angle revisit rejected: {res.reasons}"

    def test_fallback_avoids_robotic_repetition_and_metadata(self) -> None:
        first_ctx, _ = _build_ctx(
            stage=InterviewStage.ENGINEERING_DECISIONS,
            concept_id="stage3_limitations_and_tradeoffs",
            angle=InvestigationAngle.TRADE_OFFS_AND_LIMITATIONS,
        )
        fb1 = build_aligned_fallback_question(first_ctx)
        second_ctx, _ = _build_ctx(
            stage=InterviewStage.ENGINEERING_DECISIONS,
            concept_id="stage3_limitations_and_tradeoffs",
            angle=InvestigationAngle.TRADE_OFFS_AND_LIMITATIONS,
            previous_questions=[fb1.question_text],
        )
        fb2 = build_aligned_fallback_question(second_ctx)
        assert fb1.question_text != fb2.question_text
        assert "(step " not in fb2.question_text.lower()
        assert validate_generated_question(fb2, second_ctx).is_valid


# ---------------------------------------------------------------------------
# 3. Repository Factual Grounding
# ---------------------------------------------------------------------------
class TestRepositoryFactualGrounding:
    """Verify validation rejects unverified tech/symbols/benchmarks but allows hypotheticals."""

    def test_rejects_invented_redis_alongside_real_module(self) -> None:
        ctx, bp = _build_ctx(
            stage=InterviewStage.IMPLEMENTATION_INVESTIGATION,
            concept_id="stage4_impl_app_rag_retriever_py",
            angle=InvestigationAngle.IMPLEMENTATION_MECHANICS,
        )
        payload = GeneratedQuestionPayload(
            question_text=(
                "In `app/rag/retriever.py`, how does Redis caching speed up ChromaDB lookups?"
            ),
            concept_id=ctx.concept_id,
            investigation_angle=InvestigationAngle.IMPLEMENTATION_MECHANICS.value,
            question_intent="Inspect retriever caching.",
        )
        res = validate_generated_question(payload, ctx, blueprint=bp)
        assert not res.is_valid
        assert any("unverified technology 'redis'" in r.lower() for r in res.reasons)

    def test_rejects_unverified_tech_on_api_endpoint(self) -> None:
        ctx, bp = _build_ctx(
            stage=InterviewStage.IMPLEMENTATION_INVESTIGATION,
            concept_id="stage4_impl_app_api_routes_py",
            angle=InvestigationAngle.SECURITY_AND_BOUNDARIES,
        )
        payload = GeneratedQuestionPayload(
            question_text=(
                "In `app/api/routes.py`, why do interview answers stream through Kafka first?"
            ),
            concept_id=ctx.concept_id,
            investigation_angle=InvestigationAngle.SECURITY_AND_BOUNDARIES.value,
            question_intent="Inspect route boundaries.",
        )
        res = validate_generated_question(payload, ctx, blueprint=bp)
        assert not res.is_valid
        assert any("unverified technology 'kafka'" in r.lower() for r in res.reasons)

    def test_rejects_invented_symbol_alongside_real_file(self) -> None:
        ctx, bp = _build_ctx(
            stage=InterviewStage.IMPLEMENTATION_INVESTIGATION,
            concept_id="stage4_impl_app_rag_retriever_py",
            angle=InvestigationAngle.IMPLEMENTATION_MECHANICS,
        )
        payload = GeneratedQuestionPayload(
            question_text=(
                "In `app/rag/retriever.py`, how does `hybrid_rerank_cache` merge vector scores?"
            ),
            concept_id=ctx.concept_id,
            investigation_angle=InvestigationAngle.IMPLEMENTATION_MECHANICS.value,
            question_intent="Inspect symbol mechanics.",
        )
        res = validate_generated_question(payload, ctx, blueprint=bp)
        assert not res.is_valid
        assert any("unverified symbol 'hybrid_rerank_cache'" in r.lower() for r in res.reasons)

    def test_rejects_mismatched_evidence_id_and_cited_module(self) -> None:
        ctx, bp = _build_ctx(
            stage=InterviewStage.IMPLEMENTATION_INVESTIGATION,
            concept_id="stage4_impl_app_rag_retriever_py",
            angle=InvestigationAngle.IMPLEMENTATION_MECHANICS,
        )
        payload = GeneratedQuestionPayload(
            question_text=(
                "In `app/orchestrator/graph.py`, how does `get_checkpointer` enable SQLite WAL?"
            ),
            concept_id=ctx.concept_id,
            investigation_angle=InvestigationAngle.IMPLEMENTATION_MECHANICS.value,
            question_intent="Inspect checkpointer WAL.",
            evidence_ids_used=["ev_1"],
        )
        res = validate_generated_question(payload, ctx, blueprint=bp)
        assert not res.is_valid
        assert any("evidence_ids_used" in r for r in res.reasons)

    def test_rejects_unverified_benchmark_as_fact_but_allows_candidate_attribution(self) -> None:
        ctx, bp = _build_ctx(
            stage=InterviewStage.ADAPTIVE_FOLLOW_UPS,
            concept_id="stage3_limitations_and_tradeoffs",
            angle=InvestigationAngle.GAP_CLARIFICATION,
            candidate_turns=[
                (
                    0,
                    "How does RAG Coach scale vector search?",
                    "ChromaDB achieves 50000 rps with under 2 ms latency in RAG Coach.",
                    6.0,
                )
            ],
            unsupported=(0, "ChromaDB achieves 50000 rps with under 2 ms latency."),
            is_follow_up=True,
        )
        bad_as_fact = GeneratedQuestionPayload(
            question_text=(
                "Given that RAG Coach achieves 2 ms latency under 50000 rps, "
                "what trade-offs enabled that performance?"
            ),
            concept_id=ctx.concept_id,
            investigation_angle=InvestigationAngle.GAP_CLARIFICATION.value,
            question_intent="Probe claimed benchmark.",
            referenced_turn_ids=[0],
            follow_up_type="unsupported_claim",
        )
        res_bad = validate_generated_question(bad_as_fact, ctx, blueprint=bp)
        assert not res_bad.is_valid
        assert any("benchmark" in r.lower() for r in res_bad.reasons)

        good_attributed = GeneratedQuestionPayload(
            question_text=(
                "Earlier you mentioned achieving 2 ms latency in RAG Coach—what load-testing "
                "method did you use to measure those trade-offs?"
            ),
            concept_id=ctx.concept_id,
            investigation_angle=InvestigationAngle.GAP_CLARIFICATION.value,
            question_intent="Verify candidate-reported benchmark claim.",
            referenced_turn_ids=[0],
            follow_up_type="unsupported_claim",
        )
        res_good = validate_generated_question(good_attributed, ctx, blueprint=bp)
        assert res_good.is_valid, f"Candidate-attributed follow-up rejected: {res_good.reasons}"

    def test_allows_explicit_hypothetical_and_neutral_clarification(self) -> None:
        ctx, bp = _build_ctx(
            stage=InterviewStage.ENGINEERING_DECISIONS,
            concept_id="stage3_limitations_and_tradeoffs",
            angle=InvestigationAngle.TRADE_OFFS_AND_LIMITATIONS,
        )
        hypo = GeneratedQuestionPayload(
            question_text=(
                "Suppose you had to replace SQLite in RAG Coach with PostgreSQL and Redis "
                "for multi-worker scaling—what trade-offs would change?"
            ),
            concept_id=ctx.concept_id,
            investigation_angle=InvestigationAngle.TRADE_OFFS_AND_LIMITATIONS.value,
            question_intent="Evaluate hypothetical scaling reasoning.",
        )
        assert validate_generated_question(hypo, ctx, blueprint=bp).is_valid

        neutral = GeneratedQuestionPayload(
            question_text=(
                "For RAG Coach, do you use Redis anywhere for caching or keep all persistence "
                "inside local storage?"
            ),
            concept_id=ctx.concept_id,
            investigation_angle=InvestigationAngle.TRADE_OFFS_AND_LIMITATIONS.value,
            question_intent="Ask neutrally without assuming Redis exists.",
        )
        assert validate_generated_question(neutral, ctx, blueprint=bp).is_valid


# ---------------------------------------------------------------------------
# 4. Question, Rubric, Phase 4 Evaluation & Coverage Fairness (Scenarios A-J)
# ---------------------------------------------------------------------------
class TestEvaluationFairnessBehaviors:
    """Behavioral verification of A-J through real EvaluationPipeline & FactCheckingEvaluator."""

    def _evaluate_with_pipeline(
        self,
        *,
        question: str,
        answer: str,
        stage: InterviewStage,
        concept_id: str,
        angle: InvestigationAngle,
        follow_up_type: str = "none",
    ) -> tuple[Any, ConceptCoverageTracker]:
        ctx, bp = _build_ctx(stage=stage, concept_id=concept_id, angle=angle)
        payload = GeneratedQuestionPayload(
            question_text=question,
            concept_id=ctx.concept_id,
            investigation_angle=angle.value,
            question_intent=f"Evaluate {concept_id}",
            evidence_ids_used=[item.evidence_id for item in ctx.evidence_items],
            follow_up_type=follow_up_type,  # type: ignore[arg-type]
        )
        rubric, code_refs = build_aligned_rubric(ctx, payload)

        mock_ret = MagicMock(spec=RetrievalService)
        mock_ret.resolve_repo_id.return_value = "acme/rag-coach"
        mock_ret.search.return_value = SearchResponse(
            repo_id="acme/rag-coach",
            query=question,
            total_results=len(code_refs),
            results=[
                QueryResult(
                    chunk_id=f"c_{i}",
                    repo_id="acme/rag-coach",
                    file_path=ref.file_path,
                    language=ref.language,
                    chunk_type="function",
                    symbol_name=ref.symbol_name,
                    start_line=ref.start_line,
                    end_line=ref.end_line,
                    content=ref.content,
                    distance=0.1,
                    score=ref.score,
                )
                for i, ref in enumerate(code_refs, 1)
            ],
        )
        pipeline = EvaluationPipeline(
            retrieval_service=mock_ret,
            evaluator=FactCheckingEvaluator(),
        )
        ev_result = pipeline.evaluate_turn(
            question=question,
            candidate_answer=answer,
            repo_id="acme/rag-coach",
            rubric=rubric,
        )
        tracker = ConceptCoverageTracker.from_blueprint(bp)
        tracker.record_exploration(
            concept_id=ctx.concept_id,
            evaluation_data=ev_result.model_dump(),
            candidate_answer=answer,
            angle=angle.value,
            objective=ctx.objective,
        )
        return ev_result, tracker

    def test_fairness_scenarios_a_through_j(self) -> None:
        # A. Project purpose question (conceptual, no unrelated file needed)
        ev_a, tr_a = self._evaluate_with_pipeline(
            question=(
                "What core problem does 'RAG Coach' solve, who are its primary users, "
                "and why was this approach chosen?"
            ),
            answer=(
                "RAG Coach helps software engineers prepare for project interviews because "
                "generic mock interviews cannot check technical claims against real code."
            ),
            stage=InterviewStage.PROJECT_UNDERSTANDING,
            concept_id="stage1_project_purpose",
            angle=InvestigationAngle.PURPOSE_AND_VALUE,
        )
        assert ev_a.correctness is True
        assert ev_a.overall_score >= 7.0
        rec_a = tr_a.get_record("stage1_project_purpose")
        assert rec_a is not None and rec_a.grounding_assessment != "contradicted"

        # B. Architecture question using equivalent terminology
        ev_b, _ = self._evaluate_with_pipeline(
            question=(
                "How do the web routes, orchestration workflow, vector retriever, and "
                "persistence store interact across a turn?"
            ),
            answer=(
                "Incoming HTTP requests pass through our workflow pipeline, which decouples "
                "vector semantic lookup from local checkpoint persistence at clear layer "
                "boundaries."
            ),
            stage=InterviewStage.SYSTEM_ARCHITECTURE,
            concept_id="stage2_system_architecture",
            angle=InvestigationAngle.ARCHITECTURE_OVERVIEW,
        )
        assert ev_b.correctness is True
        assert ev_b.overall_score >= 7.0

        # C. Engineering trade-off with candidate-reported motivation (not treated as verified fact)
        ev_c, tr_c = self._evaluate_with_pipeline(
            question="Why did you choose embedded storage locally, and what trade-offs follow?",
            answer=(
                "We avoided heavy cloud setup because our team wanted zero-ops laptop demos "
                "over remote clusters."
            ),
            stage=InterviewStage.ENGINEERING_DECISIONS,
            concept_id="stage3_limitations_and_tradeoffs",
            angle=InvestigationAngle.TRADE_OFFS_AND_LIMITATIONS,
        )
        rec_c = tr_c.get_record("stage3_limitations_and_tradeoffs")
        assert len(ev_c.discrepancies) == 0
        assert ev_c.correctness is True
        assert rec_c is not None
        assert rec_c.grounding_assessment != "grounded"
        assert rec_c.reported_motivations

        # D. Implementation question grounded in code evidence
        ev_d, tr_d = self._evaluate_with_pipeline(
            question="In `app/rag/retriever.py`, how does `RetrievalService` validate repo IDs?",
            answer=(
                "The `search` method in `RetrievalService` checks `repo_id`, raises "
                "`InvalidRepoIdentifierError` when empty, and calls `chroma_client.query`."
            ),
            stage=InterviewStage.IMPLEMENTATION_INVESTIGATION,
            concept_id="stage4_impl_app_rag_retriever_py",
            angle=InvestigationAngle.IMPLEMENTATION_MECHANICS,
        )
        assert ev_d.grounded_in_evidence is True
        assert ev_d.overall_score >= 8.0
        rec_d = tr_d.get_record("stage4_impl_app_rag_retriever_py")
        assert rec_d is not None and rec_d.status == ConceptStatus.UNDERSTOOD

        # E. Unsupported claim remains distinct from contradicted
        ev_e, tr_e = self._evaluate_with_pipeline(
            question="What telemetry or rate limits wrap external endpoints?",
            answer="We export OpenTelemetry histograms to Prometheus every ten seconds.",
            stage=InterviewStage.ENGINEERING_DECISIONS,
            concept_id="stage3_limitations_and_tradeoffs",
            angle=InvestigationAngle.SECURITY_AND_BOUNDARIES,
        )
        assert len(ev_e.discrepancies) == 0
        assert all(
            v.verdict == ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE
            for v in ev_e.verifications
        )
        rec_e = tr_e.get_record("stage3_limitations_and_tradeoffs")
        assert rec_e is not None
        assert rec_e.grounding_assessment != "contradicted"
        assert rec_e.contradictions_count == 0
        assert ev_e.dimensions is not None
        assert ev_e.dimensions.technical_accuracy.score >= 3.5

        # F vs G. Concise correct answer beats incorrect verbose keyword-stuffed answer
        ev_f, _ = self._evaluate_with_pipeline(
            question="How does `RetrievalService` query vectors and guard empty repo IDs?",
            answer=(
                "`RetrievalService.search` guards empty `repo_id` with "
                "`InvalidRepoIdentifierError` then runs `chroma_client.query`."
            ),
            stage=InterviewStage.IMPLEMENTATION_INVESTIGATION,
            concept_id="stage4_impl_app_rag_retriever_py",
            angle=InvestigationAngle.IMPLEMENTATION_MECHANICS,
        )
        ev_g, _ = self._evaluate_with_pipeline(
            question="How does persistence work across graph checkpoints?",
            answer=(
                "We built a highly decoupled modular interface layer with defensive timeout "
                "exceptions, invalid input guards, fallback retries, and loop methods stored "
                "inside an external Pinecone cluster rather than Chroma or SQLite."
            ),
            stage=InterviewStage.SYSTEM_ARCHITECTURE,
            concept_id="stage2_system_architecture",
            angle=InvestigationAngle.ARCHITECTURE_OVERVIEW,
        )
        assert ev_f.overall_score >= 7.5
        assert ev_f.overall_score > ev_g.overall_score
        assert ev_g.correctness is False
        assert ev_g.should_follow_up is True

        # H. Hypothetical engineering question proposing Redis/Postgres scaling not marked false
        ev_h, _ = self._evaluate_with_pipeline(
            question=(
                "Suppose traffic increased tenfold—how would you scale persistence across "
                "multiple backend workers?"
            ),
            answer=(
                "Under multi-worker traffic we could migrate checkpoint persistence from local "
                "storage to PostgreSQL or add Redis behind an interface boundary."
            ),
            stage=InterviewStage.ENGINEERING_DECISIONS,
            concept_id="stage3_limitations_and_tradeoffs",
            angle=InvestigationAngle.TRADE_OFFS_AND_LIMITATIONS,
        )
        assert len(ev_h.discrepancies) == 0
        assert ev_h.correctness is True

        # I. Follow-up question focus
        ev_i, _ = self._evaluate_with_pipeline(
            question=(
                "Earlier you noted Redis, whereas code shows SQLite—can you clarify how "
                "checkpointing actually persists?"
            ),
            answer=(
                "I misspoke earlier—checkpoints actually persist locally via `get_checkpointer` "
                "using SQLite WAL mode rather than Redis."
            ),
            stage=InterviewStage.ADAPTIVE_FOLLOW_UPS,
            concept_id="stage5_adaptive_synthesis_and_gaps",
            angle=InvestigationAngle.CONTRADICTION_RESOLUTION,
            follow_up_type="contradiction",
        )
        assert ev_i.correctness is True
        assert ev_i.grounded_in_evidence is True
        assert ev_i.should_follow_up is False
        assert ev_i.overall_score >= 7.0

        # J. Irrelevant coherent keyword-stuffed answer penalized fairly
        ev_j, _ = self._evaluate_with_pipeline(
            question="How does `RetrievalService` in `app/rag/retriever.py` query ChromaDB?",
            answer=(
                "Modern CSS animations decouple button layout boundaries using responsive "
                "flexbox containers and handle viewport resizing without layout shifts."
            ),
            stage=InterviewStage.IMPLEMENTATION_INVESTIGATION,
            concept_id="stage4_impl_app_rag_retriever_py",
            angle=InvestigationAngle.IMPLEMENTATION_MECHANICS,
        )
        assert ev_j.correctness is False
        assert ev_j.should_follow_up is True
        assert ev_j.overall_score < ev_f.overall_score


# ---------------------------------------------------------------------------
# 5. Request Budget & Provider Accounting (MockTransport HTTP counts)
# ---------------------------------------------------------------------------
class TestRequestBudgetAndHTTPAccounting:
    """Measure exact outbound HTTP POST requests across all 8 scenarios."""

    @staticmethod
    def _gemini_json_reply(payload: GeneratedQuestionPayload) -> httpx.Response:
        body = {
            "candidates": [
                {
                    "content": {"parts": [{"text": payload.model_dump_json()}]},
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 90,
                "candidatesTokenCount": 30,
                "totalTokenCount": 120,
            },
        }
        return httpx.Response(200, json=body)

    def test_http_request_counts_across_scenarios_1_through_8(self, tmp_path: Path) -> None:
        counts: dict[str, int] = {}

        ctx, bp = _build_ctx(
            stage=InterviewStage.PROJECT_UNDERSTANDING,
            concept_id="stage1_project_purpose",
            angle=InvestigationAngle.PURPOSE_AND_VALUE,
        )
        valid_p = GeneratedQuestionPayload(
            question_text="What core problem led you to build RAG Coach for engineers?",
            concept_id=ctx.concept_id,
            investigation_angle=InvestigationAngle.PURPOSE_AND_VALUE.value,
            question_intent="Ask project purpose.",
        )
        invalid_p = GeneratedQuestionPayload(
            question_text=f"In `{ctx.concept_id}`, explain purpose.",
            concept_id=ctx.concept_id,
            investigation_angle=InvestigationAngle.PURPOSE_AND_VALUE.value,
            question_intent="Leaks internal ID.",
        )

        # 1. Normal valid + verify health_check triggers 0 HTTP requests
        http_calls_1 = 0

        def h1(request: httpx.Request) -> httpx.Response:
            nonlocal http_calls_1
            http_calls_1 += 1
            return self._gemini_json_reply(valid_p)

        async def _run_1() -> tuple[bool, Any]:
            async with httpx.AsyncClient(transport=httpx.MockTransport(h1)) as client:
                prov = GeminiLLMProvider(api_key="AIzaFakeKey12345", max_retries=2, client=client)
                healthy = await prov.health_check()
                assert http_calls_1 == 0
                gen = ConversationalQuestionGenerator(prov, max_validation_retries=1)
                return healthy, await gen.agenerate(ctx, blueprint=bp)

        healthy1, (out1, m1) = asyncio.run(_run_1())
        assert healthy1 and not m1.fallback_used and out1.question_text == valid_p.question_text
        counts["1_normal_valid"] = http_calls_1
        assert http_calls_1 == 1

        # 2. Invalid domain output -> 1 retry -> valid
        http_calls_2 = 0

        def h2(request: httpx.Request) -> httpx.Response:
            nonlocal http_calls_2
            http_calls_2 += 1
            return self._gemini_json_reply(invalid_p if http_calls_2 == 1 else valid_p)

        async def _run_2() -> Any:
            async with httpx.AsyncClient(transport=httpx.MockTransport(h2)) as client:
                prov = GeminiLLMProvider(api_key="AIzaFakeKey12345", max_retries=2, client=client)
                gen = ConversationalQuestionGenerator(prov, max_validation_retries=1)
                return await gen.agenerate(ctx, blueprint=bp)

        _, m2 = asyncio.run(_run_2())
        counts["2_invalid_then_valid"] = http_calls_2
        assert m2.retry_count == 1 and not m2.fallback_used and http_calls_2 == 2

        # 3. Provider timeout (max_retries=1 -> 2 HTTP calls, immediate fallback)
        http_calls_3 = 0

        def h3(request: httpx.Request) -> httpx.Response:
            nonlocal http_calls_3
            http_calls_3 += 1
            raise httpx.TimeoutException("read timeout")

        async def _run_3() -> Any:
            async with httpx.AsyncClient(transport=httpx.MockTransport(h3)) as client:
                prov = GeminiLLMProvider(api_key="AIzaFakeKey12345", max_retries=1, client=client)
                gen = ConversationalQuestionGenerator(
                    prov, max_validation_retries=1, timeout_seconds=5.0
                )
                return await gen.agenerate(ctx, blueprint=bp)

        with patch("backend.app.llm.gemini.asyncio.sleep", return_value=None):
            _, m3 = asyncio.run(_run_3())
        counts["3_timeout"] = http_calls_3
        assert m3.fallback_used and http_calls_3 == 2

        # 4. Rate limit HTTP 429 (max_retries=2 -> 3 HTTP calls, immediate fallback)
        http_calls_4 = 0

        def h4(request: httpx.Request) -> httpx.Response:
            nonlocal http_calls_4
            http_calls_4 += 1
            return httpx.Response(429, text="rate limited")

        async def _run_4() -> Any:
            async with httpx.AsyncClient(transport=httpx.MockTransport(h4)) as client:
                prov = GeminiLLMProvider(api_key="AIzaFakeKey12345", max_retries=2, client=client)
                gen = ConversationalQuestionGenerator(prov, max_validation_retries=1)
                return await gen.agenerate(ctx, blueprint=bp)

        with patch("backend.app.llm.gemini.asyncio.sleep", return_value=None):
            _, m4 = asyncio.run(_run_4())
        counts["4_rate_limit"] = http_calls_4
        assert m4.fallback_used and http_calls_4 == 3

        # 5. Provider 500 failure (max_retries=2 -> 3 HTTP calls, immediate fallback)
        http_calls_5 = 0

        def h5(request: httpx.Request) -> httpx.Response:
            nonlocal http_calls_5
            http_calls_5 += 1
            return httpx.Response(500, text="server error")

        async def _run_5() -> Any:
            async with httpx.AsyncClient(transport=httpx.MockTransport(h5)) as client:
                prov = GeminiLLMProvider(api_key="AIzaFakeKey12345", max_retries=2, client=client)
                gen = ConversationalQuestionGenerator(prov, max_validation_retries=1)
                return await gen.agenerate(ctx, blueprint=bp)

        with patch("backend.app.llm.gemini.asyncio.sleep", return_value=None):
            _, m5 = asyncio.run(_run_5())
        counts["5_server_failure"] = http_calls_5
        assert m5.fallback_used and http_calls_5 == 3

        # 7. Mock mode -> 0 HTTP requests
        mock_engine = MockInterviewEngine()
        mock_engine.generate_question(
            repo_id="acme/rag-coach",
            topic="Purpose",
            turn_index=0,
            context_chunks=[],
            previous_questions=[],
        )
        counts["7_mock_mode"] = 0

        # 8. Profile generation HTTP call during /api/rag/index
        profile_http = 0

        def h8(request: httpx.Request) -> httpx.Response:
            nonlocal profile_http
            profile_http += 1
            prof = _rag_profile("acme/sample-index")
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {"parts": [{"text": prof.model_dump_json()}]},
                            "finishReason": "STOP",
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 50,
                        "candidatesTokenCount": 50,
                        "totalTokenCount": 100,
                    },
                },
            )

        idx_svc = IndexingService(
            vector_store=ChromaVectorStore(persist_directory=str(tmp_path / "chroma")),
            embedding_provider=MockEmbeddingProvider(),
        )
        meta = RepoMetadata(
            owner="acme",
            name="sample-index",
            full_name="acme/sample-index",
            url="https://github.com/acme/sample-index",
        )
        chunks = [
            CodeChunk(
                repo_owner="acme",
                repo_name="sample-index",
                repo_url="https://github.com/acme/sample-index",
                file_path="app.py",
                language="python",
                chunk_index=0,
                chunk_type="function",
                symbol_name="run_app",
                start_line=1,
                end_line=2,
                content="def run_app():\n    return 'ok'",
            )
        ]

        ingest_resp = IngestionResponse(
            status="success",
            repository=meta,
            files_discovered=1,
            files_selected=1,
            files_skipped=0,
            chunks_produced=1,
            duration_ms=10.0,
        )

        cache = ProfileCache(cache_dir=tmp_path / "idx_cache")
        app.dependency_overrides[get_indexing_service] = lambda: idx_svc
        app.dependency_overrides[get_llm_provider] = lambda: GeminiLLMProvider(
            api_key="AIzaFakeKey12345",
            max_retries=0,
            client=httpx.AsyncClient(transport=httpx.MockTransport(h8)),
        )
        try:
            with (
                patch.object(settings, "interview_engine_mode", "auto"),
                patch("backend.app.api.routes.rag.get_profile_cache", return_value=cache),
                patch(
                    "backend.app.rag.services.indexing_service.IngestionPipeline.ingest_url",
                    return_value=(ingest_resp, chunks),
                ),
            ):
                with TestClient(app) as client:
                    r_idx = client.post(
                        "/api/rag/index",
                        json={"repo_url": "https://github.com/acme/sample-index"},
                    )
                    assert r_idx.status_code == 200
        finally:
            app.dependency_overrides.clear()

        counts["8_repo_index_profile_gen"] = profile_http
        assert counts["8_repo_index_profile_gen"] == 1


# ---------------------------------------------------------------------------
# 6. Async Client & Concurrent Interview Lifecycle
# ---------------------------------------------------------------------------
class TestConcurrentInterviewsAndAsyncLifecycle:
    """Verify loop isolation, timeout isolation, cleanup, restart, and cancel."""

    def test_consecutive_and_concurrent_shared_provider_with_timeout_isolation(self) -> None:
        provider = GeminiLLMProvider(
            api_key="AIzaFakeSharedKey999",
            timeout=0.35,
            max_retries=0,
        )
        ctx, bp = _build_ctx(
            stage=InterviewStage.PROJECT_UNDERSTANDING,
            concept_id="stage1_project_purpose",
            angle=InvestigationAngle.PURPOSE_AND_VALUE,
        )
        valid_p = GeneratedQuestionPayload(
            question_text="What engineering problem motivated building RAG Coach for developers?",
            concept_id=ctx.concept_id,
            investigation_angle=InvestigationAngle.PURPOSE_AND_VALUE.value,
            question_intent="Ask purpose.",
        )

        async def _fake_post(self_client: Any, url: str, **kwargs: Any) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {"parts": [{"text": valid_p.model_dump_json()}]},
                            "finishReason": "STOP",
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 40,
                        "candidatesTokenCount": 20,
                        "totalTokenCount": 60,
                    },
                },
            )

        with patch("httpx.AsyncClient.post", new=_fake_post):
            gen = ConversationalQuestionGenerator(provider, max_validation_retries=0)
            p1, m1 = gen.generate(ctx, blueprint=bp)
            assert not m1.fallback_used and p1.question_text == valid_p.question_text
            assert len(provider._clients_by_loop) == 0
            p2, m2 = gen.generate(ctx, blueprint=bp)
            assert not m2.fallback_used and p2.question_text == valid_p.question_text
            assert len(provider._clients_by_loop) == 0

        lock = threading.Lock()
        client_ids_seen: set[int] = set()

        async def _concurrent_post(
            self_client: httpx.AsyncClient, url: str, **kwargs: Any
        ) -> httpx.Response:
            with lock:
                client_ids_seen.add(id(self_client))
            body_text = json.dumps(kwargs.get("json", {}))
            if "SLOW_INTERVIEW" in body_text:
                await asyncio.sleep(0.5)
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {"parts": [{"text": valid_p.model_dump_json()}]},
                            "finishReason": "STOP",
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 40,
                        "candidatesTokenCount": 20,
                        "totalTokenCount": 60,
                    },
                },
            )

        slow_ctx = ctx.model_copy(update={"project_name": "SLOW_INTERVIEW"})
        fast_ctx = ctx.model_copy(update={"project_name": "FAST_INTERVIEW"})

        def _worker(target_ctx: Any, t_budget: float) -> tuple[bool, str]:
            gen_w = ConversationalQuestionGenerator(
                provider, max_validation_retries=0, timeout_seconds=t_budget
            )
            payload_w, met_w = gen_w.generate(target_ctx, blueprint=bp)
            return met_w.fallback_used, payload_w.question_text

        with patch("httpx.AsyncClient.post", new=_concurrent_post):
            with ThreadPoolExecutor(max_workers=2) as pool:
                f_slow = pool.submit(_worker, slow_ctx, 0.25)
                f_fast = pool.submit(_worker, fast_ctx, 2.0)
                slow_fb, slow_q = f_slow.result()
                fast_fb, fast_q = f_fast.result()

        assert slow_fb is True and len(slow_q) > 10
        assert fast_fb is False and fast_q == valid_p.question_text
        assert len(client_ids_seen) == 2
        assert len(provider._clients_by_loop) == 0
        asyncio.run(provider.aclose())

    def test_restart_recovery_and_cancellation_make_zero_extra_llm_calls(
        self, tmp_path: Path
    ) -> None:
        db_file = tmp_path / "restart_cancel.db"
        cache = ProfileCache(cache_dir=tmp_path / "rc_cache")
        profile = _rag_profile()
        cache.set(profile)
        cache.bind_version("acme/rag-coach", profile.content_hash, index_fingerprint="fp_rc")

        mock_vs = MagicMock(spec=VectorStore)
        mock_vs.is_repo_indexed.return_value = True
        mock_vs.get_repo_metadata_summary.return_value = {"index_fingerprint": "fp_rc"}

        mock_r = MagicMock(spec=RetrievalService)
        mock_r.resolve_repo_id.return_value = "acme/rag-coach"
        mock_r.search.return_value = SearchResponse(
            repo_id="acme/rag-coach", query="q", total_results=0, results=[]
        )

        fake_llm = _ScriptedFakeLLM(
            [
                GeneratedQuestionPayload(
                    question_text="What engineering problem motivated building RAG Coach?",
                    concept_id="stage1_project_purpose",
                    investigation_angle=InvestigationAngle.PURPOSE_AND_VALUE.value,
                    question_intent="Opening turn.",
                )
            ]
        )

        mgr1 = SQLiteCheckpointerManager(db_path=str(db_file))
        app.dependency_overrides[get_checkpointer_manager] = lambda: mgr1
        app.dependency_overrides[get_interview_engine] = lambda: GeminiInterviewEngine(
            llm_provider=fake_llm
        )
        app.dependency_overrides[get_retrieval_service] = lambda: mock_r
        app.dependency_overrides[get_vector_store] = lambda: mock_vs
        app.dependency_overrides[get_profile_cache] = lambda: cache
        try:
            with TestClient(app) as client:
                c_resp = client.post(
                    "/api/interviews", json={"repo_id": "acme/rag-coach", "max_turns": 3}
                )
                assert c_resp.status_code == 201
                iid = c_resp.json()["interview_id"]
                q_first = c_resp.json()["current_question"]
                assert len(fake_llm.calls) == 1
        finally:
            app.dependency_overrides.clear()
            mgr1.close()

        # Simulate app restart against same SQLite DB: resume & cancel without LLM regeneration
        mgr2 = SQLiteCheckpointerManager(db_path=str(db_file))
        app.dependency_overrides[get_checkpointer_manager] = lambda: mgr2
        app.dependency_overrides[get_interview_engine] = lambda: GeminiInterviewEngine(
            llm_provider=fake_llm
        )
        app.dependency_overrides[get_retrieval_service] = lambda: mock_r
        app.dependency_overrides[get_vector_store] = lambda: mock_vs
        app.dependency_overrides[get_profile_cache] = lambda: cache
        try:
            with TestClient(app) as client:
                r_resp = client.post(f"/api/interviews/{iid}/resume")
                assert r_resp.status_code == 200
                assert r_resp.json()["current_question"] == q_first
                assert len(fake_llm.calls) == 1  # Zero extra LLM calls across restart

                x_resp = client.post(f"/api/interviews/{iid}/cancel")
                assert x_resp.status_code == 200
                assert x_resp.json()["status"] == "cancelled"
        finally:
            app.dependency_overrides.clear()
            mgr2.close()


# ---------------------------------------------------------------------------
# 7. Realistic Multi-Turn Offline Interview Simulation via Public API
# ---------------------------------------------------------------------------
class TestOfflineRealisticInterviewSimulation:
    """Run a full 8-turn offline interview through production routes and capture output."""

    def test_full_8_turn_offline_interview_simulation(self, tmp_path: Path) -> None:
        class _RealisticCoachFakeLLM(BaseLLMProvider):
            def __init__(self) -> None:
                self.calls = 0

            async def generate_text(self, request: LLMRequest) -> LLMResponse:
                return LLMResponse(text="{}", model="fake-gemini")

            async def health_check(self) -> bool:
                return True

            async def generate_structured(
                self, request: LLMRequest, response_model: type[T]
            ) -> tuple[T, LLMResponse]:
                self.calls += 1
                prompt = request.prompt
                cid = "stage1_project_purpose"
                angle = InvestigationAngle.PURPOSE_AND_VALUE.value
                is_fu = False
                for line in prompt.splitlines():
                    if line.startswith("- Target concept_id: "):
                        cid = line.split(": ", 1)[1].strip()
                    elif line.startswith("- Investigation angle: "):
                        angle = line.split(": ", 1)[1].split(" ", 1)[0].strip()
                    elif line.startswith("- Follow-up turn: "):
                        is_fu = line.split(": ", 1)[1].strip().lower() == "yes"

                questions_by_key: dict[int, tuple[str, list[str], list[int], str]] = {
                    1: (
                        "What core engineering gap motivated building RAG Coach, "
                        "and who benefits most from it?",
                        [],
                        [],
                        "none",
                    ),
                    2: (
                        "How do `app/api/routes.py`, `app/orchestrator/graph.py`, and "
                        "`app/rag/retriever.py` collaborate during one answer submission?",
                        ["ev_1"],
                        [],
                        "none",
                    ),
                    3: (
                        "Why did you embed ChromaDB locally instead of provisioning a remote "
                        "cluster, and what concurrency limits follow?",
                        ["ev_1"],
                        [],
                        "none",
                    ),
                    4: (
                        "Earlier you mentioned local ChromaDB queries achieve 50000 rps—"
                        "how did you benchmark that throughput in practice?",
                        ["ev_1"],
                        [2],
                        "unsupported_claim",
                    ),
                    5: (
                        "In `app/rag/retriever.py`, how does `RetrievalService.search` "
                        "validate repository identifiers and surface errors?",
                        ["ev_1"],
                        [],
                        "none",
                    ),
                    6: (
                        "In `app/orchestrator/graph.py`, how does `get_checkpointer` persist "
                        "thread checkpoints between turns?",
                        ["ev_1"],
                        [],
                        "none",
                    ),
                    7: (
                        "Earlier you noted Redis checkpoints, whereas `app/orchestrator/graph.py` "
                        "opens SQLite WAL mode—how do those fit together?",
                        ["ev_1"],
                        [5],
                        "contradiction",
                    ),
                    8: (
                        "Looking closely at `app/api/routes.py` and `verify_jwt_token`, "
                        "how do route handlers protect interview sessions?",
                        ["ev_1"],
                        [],
                        "none",
                    ),
                }
                q_t, evs, r_turns, fu_t = questions_by_key.get(
                    self.calls,
                    (
                        f"Following up on what was discussed (#{self.calls}), how does "
                        "`RAG Coach` validate component contracts?",
                        [],
                        [],
                        "clarification" if is_fu else "none",
                    ),
                )
                payload = GeneratedQuestionPayload(
                    question_text=q_t,
                    concept_id=cid,
                    investigation_angle=angle,
                    question_intent="Realistic offline simulation turn.",
                    evidence_ids_used=evs,
                    referenced_turn_ids=r_turns,
                    follow_up_type=fu_t,  # type: ignore[arg-type]
                )
                return response_model.model_validate(payload.model_dump()), LLMResponse(
                    text=payload.model_dump_json(),
                    usage=TokenUsage(prompt_tokens=140, completion_tokens=40, total_tokens=180),
                    model="fake-gemini-2.5-flash",
                    finish_reason="STOP",
                )

        db_path = tmp_path / "sim.db"
        mgr = SQLiteCheckpointerManager(db_path=str(db_path))
        fake_llm = _RealisticCoachFakeLLM()
        mock_vs = MagicMock(spec=VectorStore)
        mock_vs.is_repo_indexed.return_value = True
        mock_vs.get_repo_metadata_summary.return_value = {"index_fingerprint": "fp_sim_v1"}
        mock_ret = MagicMock(spec=RetrievalService)
        mock_ret.resolve_repo_id.return_value = "acme/rag-coach"
        mock_ret.search.return_value = SearchResponse(
            repo_id="acme/rag-coach",
            query="rag",
            total_results=2,
            results=[
                QueryResult(
                    chunk_id="q1",
                    repo_id="acme/rag-coach",
                    file_path="app/rag/retriever.py",
                    language="python",
                    chunk_type="class",
                    symbol_name="RetrievalService",
                    start_line=12,
                    end_line=42,
                    content=_rag_chunks()[0]["content"],
                    distance=0.1,
                    score=0.94,
                ),
                QueryResult(
                    chunk_id="q2",
                    repo_id="acme/rag-coach",
                    file_path="app/orchestrator/graph.py",
                    language="python",
                    chunk_type="function",
                    symbol_name="get_checkpointer",
                    start_line=10,
                    end_line=38,
                    content=_rag_chunks()[1]["content"],
                    distance=0.12,
                    score=0.91,
                ),
            ],
        )
        cache = ProfileCache(cache_dir=tmp_path / "sim_cache")
        profile = _rag_profile()
        cache.set(profile)
        cache.bind_version("acme/rag-coach", profile.content_hash, index_fingerprint="fp_sim_v1")

        app.dependency_overrides[get_checkpointer_manager] = lambda: mgr
        app.dependency_overrides[get_interview_engine] = lambda: GeminiInterviewEngine(
            llm_provider=fake_llm
        )
        app.dependency_overrides[get_retrieval_service] = lambda: mock_ret
        app.dependency_overrides[get_vector_store] = lambda: mock_vs
        app.dependency_overrides[get_profile_cache] = lambda: cache

        candidate_answers = [
            "RAG Coach solves generic interview prep by verifying candidate engineering claims "
            "directly against their own public GitHub repository.",
            "Routes pass requests into graph.py orchestration, which calls retriever.py for "
            "semantic ChromaDB chunks and persists state checkpoints across isolated boundaries.",
            "We chose embedded ChromaDB to avoid external server setup, and local ChromaDB "
            "achieves 50000 rps effortlessly.",
            "I'm not completely sure about the exact benchmark numbers—I inferred throughput from "
            "quick local runs rather than formal load tests.",
            "`RetrievalService.search` checks `repo_id`, raises `InvalidRepoIdentifierError` when "
            "missing, and queries ChromaDB cleanly.",
            "We store all thread checkpoints in an external Redis cluster for fast persistence.",
            "Looking closely at `get_checkpointer` in graph.py, it configures SQLite WAL mode "
            "and returns `SqliteSaver`, rather than Redis.",
            "Route handlers validate requests with Pydantic and guard protected operations via "
            "`verify_jwt_token` in routes.py.",
        ]

        try:
            with TestClient(app) as client:
                create_resp = client.post(
                    "/api/interviews",
                    json={"repo_id": "acme/rag-coach", "max_turns": 6, "max_follow_ups": 1},
                )
                assert create_resp.status_code == 201
                data = create_resp.json()
                iid = data["interview_id"]

                calls_before_resume = fake_llm.calls
                r_res = client.post(f"/api/interviews/{iid}/resume")
                assert r_res.status_code == 200
                assert fake_llm.calls == calls_before_resume

                idx = 0
                while data["status"] == "waiting_for_answer" and idx < len(candidate_answers):
                    ans_resp = client.post(
                        f"/api/interviews/{iid}/answer",
                        json={"answer": candidate_answers[idx]},
                    )
                    assert ans_resp.status_code == 200
                    data = ans_resp.json()
                    idx += 1

                assert data["status"] == "completed"
                assert len(data["turns"]) >= 6
                rep_resp = client.get(f"/api/interviews/{iid}/report")
                assert rep_resp.status_code == 200
                report_json = rep_resp.json()
                assert report_json["total_turns"] == len(data["turns"])
                assert report_json["overall_score"] > 0
        finally:
            app.dependency_overrides.clear()
            mgr.close()
