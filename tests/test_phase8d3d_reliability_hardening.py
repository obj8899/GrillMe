"""Phase 8D.3D offline reliability, retry/deadline, diagnostics & fallback hardening tests."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypeVar
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from langgraph.types import Command
from pydantic import BaseModel

import backend.app.interview  # noqa: F401
from backend.app.core.config import Settings, settings
from backend.app.evaluation import (
    EvaluationMode,
    EvaluationPipeline,
    FactCheckingEvaluator,
    GeminiSemanticJudge,
    GeminiSemanticJudgePayload,
    ProviderAvailabilityGuard,
    build_semantic_evaluation_request,
    resolve_evaluation_mode,
)
from backend.app.intelligence.blueprint import (
    BlueprintConcept,
    InterviewBlueprint,
    InterviewStage,
)
from backend.app.intelligence.question_generator import (
    ConversationalQuestionGenerator,
    build_generation_context,
)
from backend.app.intelligence.question_models import GeneratedQuestionPayload
from backend.app.interview.checkpointer import (
    SQLiteCheckpointerManager,
    make_thread_config,
    sqlite_checkpointer_context,
)
from backend.app.interview.dependencies import get_evaluation_pipeline, get_interview_engine
from backend.app.interview.engine.gemini import GeminiInterviewEngine
from backend.app.interview.engine.mock import MockInterviewEngine
from backend.app.interview.engine.models import ContextChunkRef
from backend.app.interview.graph import build_interview_graph
from backend.app.interview.models import CreateInterviewRequest
from backend.app.interview.services.interview_service import InterviewService
from backend.app.interview.state import create_initial_interview_state
from backend.app.llm.base import BaseLLMProvider
from backend.app.llm.exceptions import (
    GeminiAPIError,
    GeminiAuthError,
    GeminiQuotaExceededError,
    GeminiTimeoutError,
)
from backend.app.llm.gemini import GeminiLLMProvider
from backend.app.llm.models import LLMRequest, LLMResponse, TokenUsage
from backend.app.rag.embeddings.mock import MockEmbeddingProvider
from backend.app.rag.models import QueryResult, SearchResponse
from backend.app.rag.services.indexing_service import IndexingService
from backend.app.rag.services.retrieval_service import RetrievalService
from backend.app.rag.vector_store.chroma_store import ChromaVectorStore

T = TypeVar("T", bound=BaseModel)


def _sample_chunks() -> list[ContextChunkRef]:
    return [
        ContextChunkRef(
            file_path="app/storage/orders_repo.py",
            start_line=10,
            end_line=30,
            symbol_name="OrdersRepository",
            content=(
                "class OrdersRepository:\n"
                "    def save_order(self, order_id: str) -> None:\n"
                "        self.pg_conn.execute('INSERT INTO orders VALUES (%s)', (order_id,))\n"
            ),
            language="python",
            score=0.92,
        ),
        ContextChunkRef(
            file_path="README.md",
            start_line=1,
            end_line=12,
            symbol_name="README.md",
            content="# OrderFlow\nOrders persist in PostgreSQL with Redis cache.",
            language="markdown",
            score=0.80,
        ),
    ]


def _make_mock_retrieval() -> Any:
    class _MockRetrieval:
        vector_store = None
        embedding_provider = MockEmbeddingProvider()

        def resolve_repo_id(self, repo_id: str | None = None, repo_url: str | None = None) -> str:
            return repo_id or "acme/orderflow"

        def search(self, request: Any) -> SearchResponse:
            return SearchResponse(
                repo_id=request.repo_id,
                query=request.query,
                results=[
                    QueryResult(
                        chunk_id="c_1",
                        repo_id=request.repo_id,
                        content=ch.content,
                        file_path=ch.file_path,
                        language=ch.language,
                        chunk_type="class",
                        symbol_name=ch.symbol_name,
                        start_line=ch.start_line or 1,
                        end_line=ch.end_line or 10,
                        score=ch.score or 0.9,
                        distance=1.0 - (ch.score or 0.9),
                        metadata={"repo_id": request.repo_id},
                    )
                    for ch in _sample_chunks()
                ],
                total_results=2,
            )

        def fetch_by_file_paths(self, repo_id: str, paths: list[str]) -> list[QueryResult]:
            return []

    return _MockRetrieval()


class TestProviderRetryBackoffAndDeadlines:
    """Section 5 & 12: Bounded 503/429/Retry-After/timeout/auth/permanent-quota checks."""

    @pytest.mark.anyio
    async def test_http_503_recovers_within_retry_budget(self) -> None:
        calls = 0

        def _handler(_: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls == 1:
                return httpx.Response(503, text="Service Unavailable")
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {"parts": [{"text": "Recovered cleanly"}]},
                            "finishReason": "STOP",
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 10,
                        "candidatesTokenCount": 5,
                        "totalTokenCount": 15,
                    },
                },
            )

        client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        provider = GeminiLLMProvider(api_key="AIzaSyValidKeyTest", max_retries=2, client=client)
        with patch("asyncio.sleep", new_callable=AsyncMock):
            resp = await provider.generate_text(LLMRequest(prompt="test"))
        assert resp.text == "Recovered cleanly"
        assert calls == 2
        assert provider.last_http_attempts == 2

    @pytest.mark.anyio
    async def test_http_429_respects_retry_after_header_and_wall_deadline(self) -> None:
        # 1. Retry-After within deadline is respected cleanly
        sleep_calls: list[float] = []
        calls = 0

        def _recover_handler(_: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls == 1:
                return httpx.Response(
                    429,
                    headers={"Retry-After": "1.5"},
                    text="Rate limit exceeded",
                )
            return httpx.Response(
                200,
                json={
                    "candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]
                },
            )

        async def _capture_sleep(secs: float) -> None:
            sleep_calls.append(secs)

        p1 = GeminiLLMProvider(
            api_key="AIzaSyValidKeyTest",
            max_retries=2,
            client=httpx.AsyncClient(transport=httpx.MockTransport(_recover_handler)),
        )
        with patch("asyncio.sleep", side_effect=_capture_sleep):
            res = await p1.generate_text(
                LLMRequest(prompt="test", wall_deadline_seconds=8.0)
            )
        assert res.text == "ok"
        assert calls == 2
        assert sleep_calls and sleep_calls[0] >= 1.5

        # 2. Retry-After exceeding remaining wall deadline fails fast without sleeping!
        excess_calls = 0

        def _long_ra_handler(_: httpx.Request) -> httpx.Response:
            nonlocal excess_calls
            excess_calls += 1
            return httpx.Response(429, headers={"Retry-After": "20"}, text="RESOURCE_EXHAUSTED")

        p2 = GeminiLLMProvider(
            api_key="AIzaSyValidKeyTest",
            max_retries=3,
            client=httpx.AsyncClient(transport=httpx.MockTransport(_long_ra_handler)),
        )
        with patch("asyncio.sleep", side_effect=_capture_sleep) as slp:
            with pytest.raises(GeminiQuotaExceededError):
                await p2.generate_text(
                    LLMRequest(prompt="test", wall_deadline_seconds=2.0)
                )
        assert excess_calls == 1
        assert slp.call_count == 0

    @pytest.mark.anyio
    async def test_permanent_quota_and_auth_failures_never_retry(self) -> None:
        perm_calls = 0

        def _perm_handler(_: httpx.Request) -> httpx.Response:
            nonlocal perm_calls
            perm_calls += 1
            return httpx.Response(
                429,
                text="You exceeded your current quota, please check your plan and billing details.",
            )

        prov_perm = GeminiLLMProvider(
            api_key="AIzaSySecretKeyLeakCheck",
            max_retries=3,
            client=httpx.AsyncClient(transport=httpx.MockTransport(_perm_handler)),
        )
        with patch("asyncio.sleep", new_callable=AsyncMock) as slp:
            with pytest.raises(GeminiQuotaExceededError):
                await prov_perm.generate_text(LLMRequest(prompt="test"))
        assert perm_calls == 1
        assert slp.call_count == 0

        auth_calls = 0

        def _auth_handler(_: httpx.Request) -> httpx.Response:
            nonlocal auth_calls
            auth_calls += 1
            return httpx.Response(403, text="Forbidden AIzaSySecretKeyLeakCheck")

        prov_auth = GeminiLLMProvider(
            api_key="AIzaSySecretKeyLeakCheck",
            max_retries=3,
            client=httpx.AsyncClient(transport=httpx.MockTransport(_auth_handler)),
        )
        with pytest.raises(GeminiAuthError) as exc_info:
            await prov_auth.generate_text(LLMRequest(prompt="test"))
        assert auth_calls == 1
        assert "AIzaSySecretKeyLeakCheck" not in str(exc_info.value)

    @pytest.mark.anyio
    async def test_timeout_during_backoff_and_shared_deadline_enforcement(self) -> None:
        async def _slow_transport(_: httpx.Request) -> httpx.Response:
            await asyncio.sleep(0.35)
            return httpx.Response(503, text="slow 503")

        t_calls = 0

        def _sync_handler(_: httpx.Request) -> httpx.Response:
            nonlocal t_calls
            t_calls += 1
            return httpx.Response(503, text="503 overload")

        # Shared wall deadline prevents 1s backoff sleep when only 0.4s budget exists
        prov = GeminiLLMProvider(
            api_key="AIzaSyValidKeyTest",
            max_retries=3,
            timeout=5.0,
            client=httpx.AsyncClient(transport=httpx.MockTransport(_sync_handler)),
        )
        t0 = time.perf_counter()
        with pytest.raises(GeminiAPIError):
            await prov.generate_text(LLMRequest(prompt="test", wall_deadline_seconds=0.45))
        elapsed = time.perf_counter() - t0
        assert t_calls == 1
        assert elapsed < 0.45

        # Timeout exception during slow transport + expired deadline fails cleanly
        slow_client = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(200))
        )
        slow_client.post = AsyncMock(side_effect=httpx.TimeoutException("timed out"))  # type: ignore[method-assign]
        prov_to = GeminiLLMProvider(api_key="AIzaSyValidKeyTest", max_retries=2, client=slow_client)
        with pytest.raises(GeminiTimeoutError):
            await prov_to.generate_text(LLMRequest(prompt="test", wall_deadline_seconds=0.3))
        assert slow_client.post.call_count == 1  # Backoff skipped cleanly under tight deadline


class TestNestedRetryPreventionAndSchemaDiagnostics:
    """Sections 4, 5, 12: Exact HTTP attempt ceilings & sanitized validation diagnostics."""

    def test_question_generator_prevents_nested_retry_multiplication(self) -> None:
        """Even when provider.max_retries=3, question gen runs at most 3 HTTP attempts total."""
        seen_overrides: list[int | None] = []
        calls = 0

        def _handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls == 1:
                return httpx.Response(503, text="transient outage")
            if calls == 2:
                # Fails app validation (leaks internal stage label) -> triggers corrective try 1
                bad_q = GeneratedQuestionPayload(
                    question_text="Walking through stage_4_impl, how does save_order work?",
                    concept_id="c_orders",
                    investigation_angle="design_rationale",
                    question_intent="Inspect orders persistence.",
                ).model_dump_json()
                return httpx.Response(
                    200, json={"candidates": [{"content": {"parts": [{"text": bad_q}]}}]}
                )
            # Corrective try 1 receives max_retries_override=0, returns 503 -> must NOT retry!
            return httpx.Response(503, text="second 503")

        prov = GeminiLLMProvider(
            api_key="AIzaSyValidKeyTest",
            max_retries=3,
            client=httpx.AsyncClient(transport=httpx.MockTransport(_handler)),
        )
        orig_gen = prov.generate_structured

        async def _spy_gen(req: LLMRequest, model: Any) -> Any:
            seen_overrides.append(req.max_retries_override)
            return await orig_gen(req, model)

        prov.generate_structured = _spy_gen  # type: ignore[method-assign,assignment]

        bp = InterviewBlueprint(
            blueprint_id="bp_nested",
            repo_id="acme/orderflow",
            content_hash="hash_nested",
            project_name="OrderFlow",
            purpose="Orders persistence",
            problem_statement="Store orders safely",
            concepts=[
                BlueprintConcept(
                    concept_id="c_orders",
                    name="OrdersRepository",
                    stage=InterviewStage.IMPLEMENTATION_INVESTIGATION,
                    description="PostgreSQL order persistence.",
                    relevant_modules=["app/storage/orders_repo.py"],
                )
            ],
        )
        state = create_initial_interview_state(
            "int_nested",
            "acme/orderflow",
            blueprint=bp.model_dump(mode="json"),
            current_plan={
                "concept_id": "c_orders",
                "concept_name": "OrdersRepository",
                "stage": InterviewStage.IMPLEMENTATION_INVESTIGATION.value,
                "angle": "design_rationale",
                "objective": "Explain OrdersRepository persistence.",
            },
        )
        ctx, _ = build_generation_context(state)
        qgen = ConversationalQuestionGenerator(
            llm_provider=prov,
            max_validation_retries=1,
            timeout_seconds=10.0,
        )
        with patch("asyncio.sleep", new_callable=AsyncMock):
            payload, metrics = qgen.generate(ctx, blueprint=bp)

        assert seen_overrides == [2, 0]
        assert calls == 3  # Strictly <= 3 HTTP attempts (not 4 * 2 = 8!)
        assert metrics.fallback_used is True
        assert payload.concept_id == "c_orders"

    def test_semantic_judge_respects_max_retries_budget_and_caps_attempts(self) -> None:
        calls = 0

        def _handler(_: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(503, text="outage")

        # Provider configured globally with max_retries=3, judge caps at 1 -> max 2 attempts!
        prov = GeminiLLMProvider(
            api_key="AIzaSyValidKeyTest",
            max_retries=3,
            client=httpx.AsyncClient(transport=httpx.MockTransport(_handler)),
        )
        chunks = _sample_chunks()
        req = build_semantic_evaluation_request(
            question="Explain OrdersRepository.",
            candidate_answer="OrdersRepository persists rows in PostgreSQL.",
            context_chunks=chunks,
            deterministic_result=FactCheckingEvaluator().evaluate(
                "Explain OrdersRepository.", "OrdersRepository persists rows in PostgreSQL.", chunks
            ),
        )
        judge = GeminiSemanticJudge(prov, max_transport_retries=1, timeout_seconds=10.0)
        with patch("asyncio.sleep", new_callable=AsyncMock):
            _, metrics, status, _ = judge.assess(req, chunks)
        assert status == "error"
        assert calls == 2
        assert metrics.http_attempts == 2
        assert metrics.retry_count == 1
        assert metrics.model == "gemini-2.5-flash"

    def test_schema_field_diagnostics_sanitized_and_usage_preserved(self) -> None:
        secret = "AIzaSyTopSecretKey99999"
        secret_snippet = "SECRET_REPO_TOKEN_XYZZY"
        bad_payload = {
            "answer_relevance": 0.75,
            "conceptual_assessment": f"Sensitive answer marker {secret_snippet}",
            "technical_correctness": 5.0,  # out of range [0, 1]
            "reasoning_quality": 0.5,
            "completeness": 0.5,
            "claim_assessments": [
                {
                    "claim_id": "c1",
                    "statement": "Orders persist in PostgreSQL.",
                    "category": "implementation",
                    "verdict": "definitely_bogus_enum",
                    "evidence_ids": ["ev_1"],
                    "justification": "Valid ref.",
                }
            ],
            "feedback": "X" * 450,  # > max_length=400
        }
        usage_meta = {
            "promptTokenCount": 1809,
            "candidatesTokenCount": 471,
            "thoughtsTokenCount": 0,
            "cachedContentTokenCount": 0,
            "totalTokenCount": 2280,
        }
        tr = httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {"parts": [{"text": json.dumps(bad_payload)}]},
                            "finishReason": "MAX_TOKENS",
                        }
                    ],
                    "usageMetadata": usage_meta,
                },
            )
        )
        prov = GeminiLLMProvider(
            api_key=secret,
            max_retries=0,
            client=httpx.AsyncClient(transport=tr),
        )
        chunks = _sample_chunks()
        build_semantic_evaluation_request(
            question="Explain OrdersRepository.",
            candidate_answer="OrdersRepository persists rows in PostgreSQL.",
            context_chunks=chunks,
            deterministic_result=FactCheckingEvaluator().evaluate(
                "Explain OrdersRepository.", "OrdersRepository persists rows in PostgreSQL.", chunks
            ),
        )
        pipe = EvaluationPipeline(
            retrieval_service=_make_mock_retrieval(),
            semantic_judge=GeminiSemanticJudge(prov),
            evaluation_mode=EvaluationMode.SHADOW,
            routing_policy="benchmark_all",
        )
        official, shadow_rec, sem_res = pipe.evaluate_turn_with_diagnostics(
            question="Explain OrdersRepository.",
            candidate_answer="OrdersRepository persists rows in PostgreSQL.",
            repo_id="acme/orderflow",
            interview_id="diag_1",
            turn_index=0,
        )
        assert sem_res is None
        assert official.overall_score > 0
        assert shadow_rec is not None
        assert shadow_rec.validation_status == "error"
        assert shadow_rec.failure_category == "schema_validation_error"
        assert shadow_rec.http_status == 200
        assert shadow_rec.finish_reason == "MAX_TOKENS"
        assert shadow_rec.truncation_detected is True
        assert shadow_rec.schema_version == "8d3b.schema.v1"
        assert shadow_rec.model == "gemini-2.5-flash"
        assert shadow_rec.token_usage_available is True
        assert shadow_rec.total_tokens == 2280

        fields = {d["field_path"]: d["error_category"] for d in shadow_rec.validation_errors}
        assert fields.get("technical_correctness") in (
            "score_out_of_range",
            "value_constraint_violation",
        )
        assert fields.get("claim_assessments.0.verdict") == "invalid_enum"
        assert fields.get("feedback") == "maximum_length_exceeded"

        serialized = json.dumps(shadow_rec.model_dump(mode="json"))
        assert secret not in serialized
        assert secret_snippet not in serialized
        assert "definitely_bogus_enum" not in serialized


class TestOutageGuardLatencyAndFallbackIntegrity:
    """Sections 6, 7, 8, 9, 12: Cooldown guard, latency budget, isolation & freeze."""

    def test_provider_outage_guard_suppresses_temporarily_and_recovers(self) -> None:
        calls = 0

        def _handler(_: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls <= 3:
                return httpx.Response(503, text="Upstream 503 overload")
            ok = GeminiSemanticJudgePayload(
                answer_relevance=1.0,
                conceptual_assessment="Accurate.",
                technical_correctness=1.0,
                reasoning_quality=0.8,
                completeness=0.8,
                feedback="Accurate.",
            ).model_dump_json()
            return httpx.Response(
                200, json={"candidates": [{"content": {"parts": [{"text": ok}]}}]}
            )

        prov = GeminiLLMProvider(
            api_key="AIzaSyValidKeyTest",
            max_retries=0,
            client=httpx.AsyncClient(transport=httpx.MockTransport(_handler)),
        )
        guard = ProviderAvailabilityGuard(failure_threshold=3, cooldown_seconds=1.2)
        judge = GeminiSemanticJudge(prov, availability_guard=guard, timeout_seconds=5.0)
        pipe = EvaluationPipeline(
            retrieval_service=_make_mock_retrieval(),
            semantic_judge=judge,
            evaluation_mode=EvaluationMode.SHADOW,
            routing_policy="benchmark_all",
        )

        for turn in range(3):
            official, rec, _ = pipe.evaluate_turn_with_diagnostics(
                "Explain OrdersRepository.",
                "OrdersRepository writes to PostgreSQL.",
                repo_id="acme/orderflow",
                turn_index=turn,
            )
            assert official.overall_score > 0
            assert rec is not None
            assert rec.routing_decision == "executed"
            assert rec.validation_status == "error"

        assert calls == 3
        assert guard.is_suppressed() is True

        # 4th turn skips shadow evaluation cleanly with zero HTTP calls!
        _, skipped_rec, _ = pipe.evaluate_turn_with_diagnostics(
            "Explain OrdersRepository.",
            "OrdersRepository writes to PostgreSQL.",
            repo_id="acme/orderflow",
            turn_index=3,
        )
        assert calls == 3
        assert skipped_rec is not None
        assert skipped_rec.routing_decision == "skipped"
        assert skipped_rec.routing_reason == "skipped:provider_cooldown"

        # Half-open recovery after cooldown expires
        guard._suppressed_until = time.monotonic() - 0.1
        _, recovered_rec, sem = pipe.evaluate_turn_with_diagnostics(
            "Explain OrdersRepository.",
            "OrdersRepository writes to PostgreSQL.",
            repo_id="acme/orderflow",
            turn_index=4,
        )
        assert calls == 4
        assert recovered_rec is not None
        assert recovered_rec.validation_status == "valid"
        assert sem is not None
        assert guard.is_suppressed() is False

    def test_end_to_end_answer_submission_latency_fallback_and_question_independence(
        self, tmp_path: Any
    ) -> None:
        """Measure simulated answer-submission latency across shadow & question failures."""
        chunks_model = _sample_chunks()

        class _SlowAndFailingLLM(BaseLLMProvider):
            def __init__(self, delay_s: float = 0.0, fail_mode: str | None = None) -> None:
                self.delay_s = delay_s
                self.fail_mode = fail_mode
                self._q_turn = 0

            async def health_check(self) -> bool:
                return True

            async def generate_text(self, request: LLMRequest) -> LLMResponse:
                return LLMResponse(text="ok", model="delayed-stub")

            async def generate_structured(
                self, request: LLMRequest, response_model: type[T]
            ) -> tuple[T, LLMResponse]:
                if self.delay_s:
                    await asyncio.sleep(self.delay_s)
                if self.fail_mode == "503":
                    raise GeminiAPIError("Upstream 503", status_code=503)
                if self.fail_mode == "429":
                    raise GeminiQuotaExceededError("Rate limit 429")
                resp_obj: BaseModel
                if response_model is GeminiSemanticJudgePayload:
                    resp_obj = GeminiSemanticJudgePayload(
                        answer_relevance=1.0,
                        conceptual_assessment="Accurate.",
                        technical_correctness=1.0,
                        reasoning_quality=0.8,
                        completeness=0.8,
                        feedback="Valid.",
                    )
                else:
                    self._q_turn += 1
                    cid_m = re.search(r"Target concept_id:\s*(\S+)", request.prompt)
                    ang_m = re.search(r"Investigation angle:\s*(\S+)", request.prompt)
                    cid_val = cid_m.group(1) if cid_m else "stage2_system_architecture"
                    ang_val = ang_m.group(1) if ang_m else "architecture_overview"
                    q_txt = (
                        "What core reliability problem does acme/orderflow solve with PostgreSQL "
                        "and README workflows?"
                        if self._q_turn == 1
                        else "How does `OrdersRepository.save_order` enforce constraints in "
                        "`app/storage/orders_repo.py`?"
                    )
                    resp_obj = GeneratedQuestionPayload(
                        question_text=q_txt,
                        concept_id=cid_val,
                        investigation_angle=ang_val,
                        question_intent="Inspect OrdersRepository behavior.",
                    )
                return response_model.model_validate(resp_obj.model_dump()), LLMResponse(
                    text=resp_obj.model_dump_json(),
                    usage=TokenUsage(total_tokens=100, has_usage_metadata=True),
                    model="delayed-stub",
                    finish_reason="STOP",
                    http_status=200,
                )

        # Build isolated ChromaDB index + SQLite checkpointer
        store = ChromaVectorStore(
            persist_directory=str(tmp_path / "chroma_lat"),
            collection_name="lat_verify",
        )
        emb = MockEmbeddingProvider()
        from backend.app.ingestion.models import CodeChunk

        Indexer = IndexingService(store, emb)
        Indexer.index_chunks(
            "acme/orderflow",
            [
                CodeChunk(
                    repo_owner="acme",
                    repo_name="orderflow",
                    repo_url="https://github.com/acme/orderflow",
                    file_path=ch.file_path,
                    language=ch.language,
                    chunk_type="class",
                    symbol_name=ch.symbol_name or "symbol",
                    start_line=ch.start_line or 1,
                    end_line=ch.end_line or 20,
                    content=ch.content,
                    chunk_index=i,
                )
                for i, ch in enumerate(chunks_model)
            ],
            force_reindex=True,
            content_hash="hash_orderflow",
        )
        ret = RetrievalService(store, emb)

        def _run_scenario(
            sid: str,
            *,
            shadow_llm: BaseLLMProvider | None,
            q_llm: BaseLLMProvider,
            shadow_timeout: float = 0.2,
            eval_mode: EvaluationMode = EvaluationMode.SHADOW,
        ) -> tuple[float, float | None, str]:
            cm = SQLiteCheckpointerManager(db_path=str(tmp_path / f"{sid}.sqlite"))
            try:
                engine = GeminiInterviewEngine(
                    llm_provider=q_llm,
                    question_generator=ConversationalQuestionGenerator(
                        q_llm, max_validation_retries=0, timeout_seconds=1.5
                    ),
                )
                judge = (
                    GeminiSemanticJudge(
                        shadow_llm, timeout_seconds=shadow_timeout, max_transport_retries=0
                    )
                    if shadow_llm is not None
                    else None
                )
                pipe = EvaluationPipeline(
                    retrieval_service=ret,
                    semantic_judge=judge,
                    evaluation_mode=eval_mode,
                    routing_policy="benchmark_all",
                )
                svc = InterviewService(
                    retrieval_service=ret,
                    vector_store=store,
                    checkpointer_manager=cm,
                    engine=engine,
                    pipeline=pipe,
                )
                created = svc.create_interview(
                    CreateInterviewRequest(repo_id="acme/orderflow", max_turns=2)
                )
                t0 = time.perf_counter()
                ans_resp = svc.submit_answer(
                    created.interview_id,
                    "OrdersRepository inserts order records into PostgreSQL tables.",
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000
                snap = svc._graph.get_state(make_thread_config(created.interview_id)).values
                q_next = snap.get("current_question") or ""
                eval_dict = ans_resp.turns[0].evaluation or {}
                score = float(eval_dict.get("overall_score", 0.0))
                return elapsed_ms, score, q_next
            finally:
                cm.close()

        det_ms, det_score, det_q = _run_scenario(
            "det_fast",
            shadow_llm=None,
            q_llm=_SlowAndFailingLLM(),
            eval_mode=EvaluationMode.DETERMINISTIC,
        )
        slow_sh_ms, slow_sh_score, slow_sh_q = _run_scenario(
            "slow_shadow",
            shadow_llm=_SlowAndFailingLLM(delay_s=1.2),  # stalls past 0.2s timeout!
            q_llm=_SlowAndFailingLLM(),
            shadow_timeout=0.2,
        )
        fail_sh_ms, fail_sh_score, fail_sh_q = _run_scenario(
            "shadow_429_independent_q",
            shadow_llm=_SlowAndFailingLLM(fail_mode="429"),
            q_llm=_SlowAndFailingLLM(),
        )
        q_fallback_ms, q_fb_score, q_fb_q = _run_scenario(
            "question_503_fallback",
            shadow_llm=_SlowAndFailingLLM(),
            q_llm=_SlowAndFailingLLM(fail_mode="503"),
        )

        # Shadow timeouts & 429s never corrupt score or question generation!
        print(
            f"LATENCY_E2E_MS: det={det_ms:.1f} slow_shadow={slow_sh_ms:.1f} "
            f"shadow_429={fail_sh_ms:.1f} q_fallback={q_fallback_ms:.1f}"
        )
        assert det_score == slow_sh_score == fail_sh_score
        assert q_fb_score is not None and q_fb_score >= 5.0
        assert slow_sh_ms < 1000.0  # 0.2s timeout protects answer turn from 1.2s stall
        assert "OrdersRepository" in slow_sh_q or "save_order" in slow_sh_q
        assert "OrdersRepository" in fail_sh_q or "save_order" in fail_sh_q
        assert len(q_fb_q.strip()) > 10  # Question fallback succeeded independently

        # Concurrent interviews sharing SQLite checkpointer stay isolated & cleanly cancellable
        cm_conc = SQLiteCheckpointerManager(db_path=str(tmp_path / "conc.sqlite"))
        try:
            svc_c = InterviewService(
                retrieval_service=ret,
                vector_store=store,
                checkpointer_manager=cm_conc,
                engine=MockInterviewEngine(),
                pipeline=EvaluationPipeline(
                    retrieval_service=ret,
                    semantic_judge=GeminiSemanticJudge(
                        _SlowAndFailingLLM(delay_s=0.05), timeout_seconds=2.0
                    ),
                    evaluation_mode=EvaluationMode.SHADOW,
                    routing_policy="benchmark_all",
                ),
            )
            i1 = svc_c.create_interview(
                CreateInterviewRequest(repo_id="acme/orderflow", max_turns=2)
            )
            i2 = svc_c.create_interview(
                CreateInterviewRequest(repo_id="acme/orderflow", max_turns=2)
            )

            with ThreadPoolExecutor(max_workers=2) as pool:
                f1 = pool.submit(
                    svc_c.submit_answer, i1.interview_id, "Orders persist in PostgreSQL."
                )
                f2 = pool.submit(
                    svc_c.submit_answer, i2.interview_id, "We use MongoDB everywhere."
                )
                r1, r2 = f1.result(), f2.result()

            assert r1.interview_id != r2.interview_id
            assert len(r1.turns) == 1 and len(r2.turns) == 1
            cancelled = svc_c.cancel_interview(i2.interview_id)
            assert cancelled.status == "cancelled"
            restored = svc_c.resume_interview(i1.interview_id)
            assert restored.status == "waiting_for_answer"
            assert len(restored.turns) == 1
        finally:
            cm_conc.close()

        # Verify SQLite checkpoint persistence across shadow re-open vs matching det graph
        with sqlite_checkpointer_context(str(tmp_path / "cp_persist.sqlite")) as cp:
            g_det = build_interview_graph(
                retrieval_service=ret,
                engine=MockInterviewEngine(),
                checkpointer=cp,
                pipeline=EvaluationPipeline(ret, evaluation_mode=EvaluationMode.DETERMINISTIC),
            )
            g = build_interview_graph(
                retrieval_service=ret,
                engine=MockInterviewEngine(),
                checkpointer=cp,
                pipeline=EvaluationPipeline(
                    ret,
                    semantic_judge=GeminiSemanticJudge(_SlowAndFailingLLM(fail_mode="503")),
                    evaluation_mode=EvaluationMode.SHADOW,
                    routing_policy="benchmark_all",
                ),
            )
            cfg_det = make_thread_config("pers_det")
            cfg = make_thread_config("pers_1")
            g_det.invoke(
                create_initial_interview_state("pers_det", "acme/orderflow", max_turns=1),
                config=cfg_det,
            )
            g_det.invoke(
                Command(resume="OrdersRepository stores rows in PostgreSQL."), config=cfg_det
            )
            g.invoke(
                create_initial_interview_state("pers_1", "acme/orderflow", max_turns=1), config=cfg
            )
            g.invoke(Command(resume="OrdersRepository stores rows in PostgreSQL."), config=cfg)
            snap_det = g_det.get_state(cfg_det).values
            snap = g.get_state(cfg).values
            assert snap["overall_score"] == snap_det["overall_score"]
            assert snap["summary_report"] is not None
            assert len(snap["shadow_comparisons"]) == 1
            assert snap["shadow_comparisons"][0]["validation_status"] == "error"

    def test_v1_production_freeze_and_hybrid_safe_fallback(self, caplog: Any) -> None:
        fresh = Settings()
        assert fresh.evaluation_mode == "deterministic"
        assert fresh.semantic_evaluation_max_retries == 1

        with caplog.at_level(logging.WARNING):
            resolved = resolve_evaluation_mode("hybrid")
        assert resolved == EvaluationMode.DETERMINISTIC
        assert any("hybrid" in rec.message.lower() for rec in caplog.records)

        # DI uses deterministic by default when global settings.evaluation_mode is deterministic
        old_mode = settings.evaluation_mode
        try:
            settings.evaluation_mode = "deterministic"
            pipe = get_evaluation_pipeline(_make_mock_retrieval(), GeminiLLMProvider(api_key=None))
            assert resolve_evaluation_mode(pipe.evaluation_mode) == EvaluationMode.DETERMINISTIC
            assert pipe.semantic_judge is None
            eng = get_interview_engine(GeminiLLMProvider(api_key="test-key"))
            assert isinstance(eng, GeminiInterviewEngine)
        finally:
            settings.evaluation_mode = old_mode
