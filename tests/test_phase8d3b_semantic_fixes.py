"""Offline tests for Phase 8D.3B normalized contracts, sub-claims, routing, tokens & replay."""

from __future__ import annotations

import asyncio
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeVar
from unittest.mock import MagicMock

import httpx
import pytest
from langgraph.types import Command
from pydantic import BaseModel, ValidationError

from backend.app.core.config import Settings
from backend.app.evaluation import (
    ClaimCategory,
    EnhancedEvaluationResult,
    EvaluationConfidence,
    EvaluationDimensions,
    EvaluationMode,
    EvaluationPipeline,
    FactCheckingEvaluator,
    FollowUpAction,
    GeminiSemanticClaimPayload,
    GeminiSemanticJudge,
    GeminiSemanticJudgePayload,
    SemanticReviewRouter,
    build_semantic_evaluation_request,
    compute_case_input_fingerprint,
    derive_benchmark_outcomes_from_semantic,
    validate_semantic_evaluation,
)
from backend.app.evaluation.models import (
    ClaimVerdict,
    ClaimVerification,
    DimensionScore,
    EvidenceBasis,
    ExtractedClaim,
)
from backend.app.interview.checkpointer import make_thread_config, sqlite_checkpointer_context
from backend.app.interview.engine.mock import MockInterviewEngine
from backend.app.interview.engine.models import ContextChunkRef
from backend.app.interview.graph import build_interview_graph
from backend.app.interview.state import create_initial_interview_state
from backend.app.llm.base import BaseLLMProvider
from backend.app.llm.gemini import GeminiLLMProvider, _sanitize_gemini_schema
from backend.app.llm.models import LLMRequest, LLMResponse, TokenUsage
from backend.app.rag.embeddings.mock import MockEmbeddingProvider
from backend.app.rag.models import QueryResult, SearchResponse
from backend.app.rag.services.retrieval_service import RetrievalService

T = TypeVar("T", bound=BaseModel)


def _sample_chunks() -> list[ContextChunkRef]:
    return [
        ContextChunkRef(
            file_path="runner/retry_policy.py",
            start_line=1,
            end_line=22,
            symbol_name="compute_backoff_seconds",
            content=(
                "def compute_backoff_seconds(attempt: int, base: float = 2.0) -> float:\n"
                "    delay = min(300.0, base * (2 ** attempt))\n"
                "    return delay + random.uniform(0.0, 0.5)\n"
            ),
            language="python",
            score=0.95,
        ),
        ContextChunkRef(
            file_path="runner/scheduler.py",
            start_line=1,
            end_line=34,
            symbol_name="JobScheduler",
            content=(
                "class JobScheduler:\n"
                "    async def poll_next_job(self, pg_conn):\n"
                "        # PostgreSQL FOR UPDATE SKIP LOCKED queue without RabbitMQ/Kafka\n"
                "        return pg_conn.execute('SELECT id FROM jobs FOR UPDATE SKIP LOCKED')\n"
            ),
            language="python",
            score=0.91,
        ),
        ContextChunkRef(
            file_path="README.md",
            start_line=1,
            end_line=12,
            symbol_name=None,
            content="# CronForge\nPostgreSQL SKIP LOCKED background runner with retry jitter.",
            language="markdown",
            score=0.82,
        ),
    ]


class TestNormalizedScoreContractsAndSchemaSerialization:
    """Section 3: Strict [0.0, 1.0] validation, schema descriptions, and payload serialization."""

    def test_sanitized_schema_and_final_http_payload_preserve_descriptions_and_bounds(self) -> None:
        raw_schema = GeminiSemanticJudgePayload.model_json_schema()
        sanitized = _sanitize_gemini_schema(raw_schema)
        props = sanitized["properties"]
        for field in (
            "answer_relevance",
            "technical_correctness",
            "reasoning_quality",
            "completeness",
        ):
            assert "0.0" in props[field]["description"]
            assert "1.0" in props[field]["description"]
            assert "0.00 =" in props[field]["description"]
            assert props[field]["minimum"] == 0.0
            assert props[field]["maximum"] == 1.0

        captured_wire_payload: dict[str, Any] = {}

        def _handler(request: httpx.Request) -> httpx.Response:
            nonlocal captured_wire_payload
            captured_wire_payload = json.loads(request.content.decode("utf-8"))
            valid_json = GeminiSemanticJudgePayload(
                answer_relevance=0.75,
                conceptual_assessment="Accurate design.",
                technical_correctness=1.0,
                reasoning_quality=0.75,
                completeness=0.5,
                feedback="Clear summary.",
            ).model_dump_json()
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": valid_json}]}}]},
            )

        provider = GeminiLLMProvider(
            api_key="test-key",
            max_retries=0,
            client=httpx.AsyncClient(transport=httpx.MockTransport(_handler)),
        )
        req = build_semantic_evaluation_request(
            question="Explain retry_policy.",
            candidate_answer="Uses exponential backoff.",
            context_chunks=_sample_chunks(),
            deterministic_result=FactCheckingEvaluator().evaluate(
                "Explain retry_policy.", "Uses exponential backoff.", _sample_chunks()
            ),
        )
        judge = GeminiSemanticJudge(llm_provider=provider)
        res, _, st, _ = judge.assess(req, _sample_chunks())
        assert st == "valid"
        assert res is not None

        schema_sent = captured_wire_payload["generationConfig"]["responseSchema"]
        assert schema_sent["properties"]["answer_relevance"]["minimum"] == 0.0
        assert schema_sent["properties"]["answer_relevance"]["maximum"] == 1.0
        assert "[0.0, 1.0]" in schema_sent["properties"]["technical_correctness"]["description"]

        prompt_sent = captured_wire_payload["contents"][0]["parts"][0]["text"]
        assert "REPOSITORY_EVIDENCE_START" in prompt_sent
        assert "CANDIDATE_ANSWER_START" in prompt_sent
        sys_sent = captured_wire_payload["systemInstruction"]["parts"][0]["text"]
        assert "NEVER use 0-5 or 0-10 scales".lower() in sys_sent.lower()

    @pytest.mark.parametrize("score", [0.0, 0.25, 0.5, 0.75, 1.0])
    def test_valid_normalized_anchor_values_accepted(self, score: float) -> None:
        obj = GeminiSemanticJudgePayload(
            answer_relevance=score,
            conceptual_assessment="Anchor check.",
            technical_correctness=score,
            reasoning_quality=score,
            completeness=score,
            feedback="Ok.",
        )
        assert obj.technical_correctness == score

    @pytest.mark.parametrize(
        "bad_val",
        [-0.01, 1.01, 5.0, 10.0, None, math.nan, math.inf, -math.inf, "0.5", True],
    )
    def test_invalid_scales_non_finite_types_and_missing_rejected_without_clamping(
        self, bad_val: Any
    ) -> None:
        raw: dict[str, Any] = {
            "answer_relevance": bad_val,
            "conceptual_assessment": "Check",
            "technical_correctness": 0.5,
            "reasoning_quality": 0.5,
            "completeness": 0.5,
            "feedback": "Check",
        }
        with pytest.raises((ValidationError, ValueError)):
            GeminiSemanticJudgePayload.model_validate(raw)


class TestStructuredSubClaimSupport:
    """Section 4: Bounded parent/sub-claim granularity and anti-bleed validation."""

    @pytest.mark.parametrize(
        ("answer", "subclaims"),
        [
            (
                "`compute_backoff_seconds` adds jitter capped at 300s, enabling 1 million tasks "
                "at 99.99% SLA.",
                [
                    (
                        "`compute_backoff_seconds` adds jitter capped at 300s",
                        "supported_implementation",
                        ["ev_1"],
                    ),
                    ("enabling 1 million tasks at 99.99% SLA", "unsupported", []),
                ],
            ),
            (
                "CronForge schedules via PostgreSQL SKIP LOCKED, and stores locks in MongoDB.",
                [
                    (
                        "CronForge schedules via PostgreSQL SKIP LOCKED",
                        "supported_implementation",
                        ["ev_2"],
                    ),
                    ("and stores locks in MongoDB", "contradicted", ["ev_2"]),
                ],
            ),
            (
                "`compute_backoff_seconds` clamps delay <=300s and `poll_next_job` uses "
                "SKIP LOCKED.",
                [
                    (
                        "`compute_backoff_seconds` clamps delay <=300s",
                        "supported_implementation",
                        ["ev_1"],
                    ),
                    ("`poll_next_job` uses SKIP LOCKED", "supported_implementation", ["ev_2"]),
                ],
            ),
            (
                "We don't use Kafka; `poll_next_job` queries PostgreSQL rows directly.",
                [
                    ("We don't use Kafka", "reasonable_technical_explanation", ["ev_2"]),
                    (
                        "`poll_next_job` queries PostgreSQL rows directly",
                        "supported_implementation",
                        ["ev_2"],
                    ),
                ],
            ),
            (
                "I previously said Kafka, but `poll_next_job` uses PostgreSQL SKIP LOCKED.",
                [
                    ("I previously said Kafka", "uncertain_statement", []),
                    (
                        "`poll_next_job` uses PostgreSQL SKIP LOCKED",
                        "supported_implementation",
                        ["ev_2"],
                    ),
                ],
            ),
            (
                "`compute_backoff_seconds` adds jitter, and we could add RabbitMQ DLQs in future.",
                [
                    ("`compute_backoff_seconds` adds jitter", "supported_implementation", ["ev_1"]),
                    ("we could add RabbitMQ DLQs in future", "hypothetical_proposal", []),
                ],
            ),
            (
                "`poll_next_job` uses SKIP LOCKED because we wanted zero external broker ops.",
                [
                    ("`poll_next_job` uses SKIP LOCKED", "supported_implementation", ["ev_2"]),
                    ("we wanted zero external broker ops", "candidate_reported_motivation", []),
                ],
            ),
        ],
    )
    def test_mixed_subclaim_combinations_validated_independently(
        self,
        answer: str,
        subclaims: list[tuple[str, str, list[str]]],
    ) -> None:
        chunks = _sample_chunks()
        req = build_semantic_evaluation_request(
            question="Explain CronForge implementation and choices.",
            candidate_answer=answer,
            context_chunks=chunks,
            deterministic_result=FactCheckingEvaluator().evaluate(
                "Explain CronForge implementation and choices.", answer, chunks
            ),
            extracted_claims=[ExtractedClaim(claim_id="c1", statement=answer)],
        )
        payload = GeminiSemanticJudgePayload(
            answer_relevance=0.75,
            conceptual_assessment="Multi-proposition answer.",
            technical_correctness=0.5,
            reasoning_quality=0.5,
            completeness=0.5,
            claim_assessments=[
                GeminiSemanticClaimPayload(
                    claim_id=f"c1_{idx}",
                    parent_claim_id="c1",
                    statement=stmt,
                    category=ClaimCategory.IMPLEMENTATION,
                    verdict=verdict,  # type: ignore[arg-type]
                    evidence_ids=ev_ids,
                    justification="Separate proposition check.",
                )
                for idx, (stmt, verdict, ev_ids) in enumerate(subclaims, start=1)
            ],
            feedback="Evaluated propositions independently.",
        )
        ok, res, errs = validate_semantic_evaluation(payload, req, chunks)
        assert ok is True, f"Unexpected validation errors: {errs}"
        assert res is not None
        assert len(res.claim_assessments) == len(subclaims)
        assert all(ca.parent_claim_id == "c1" for ca in res.claim_assessments)
        assert res.claim_assessments[0].sub_claim_id == "c1.1"
        assert res.claim_assessments[1].sub_claim_id == "c1.2"

    def test_rejects_excess_duplicate_and_prevents_evidence_bleed(self) -> None:
        chunks = _sample_chunks()
        ans = "`compute_backoff_seconds` caps delay at 300s and scales to 1 million tasks."
        req = build_semantic_evaluation_request(
            question="Explain backoff scaling.",
            candidate_answer=ans,
            context_chunks=chunks,
            deterministic_result=FactCheckingEvaluator().evaluate("Explain backoff.", ans, chunks),
            extracted_claims=[ExtractedClaim(claim_id="c1", statement=ans)],
        )

        # 1. Excess (>3) sub-claims rejected
        excess_payload = GeminiSemanticJudgePayload(
            answer_relevance=0.5,
            conceptual_assessment="Too many splits.",
            technical_correctness=0.5,
            reasoning_quality=0.5,
            completeness=0.5,
            claim_assessments=[
                GeminiSemanticClaimPayload(
                    claim_id=f"c1_{i}",
                    parent_claim_id="c1",
                    statement=ans,
                    verdict="supported_implementation",  # type: ignore[arg-type]
                    evidence_ids=["ev_1"],
                    justification="Split",
                )
                for i in range(1, 5)
            ],
            feedback="Too many splits.",
        )
        ok_ex, _, errs_ex = validate_semantic_evaluation(excess_payload, req, chunks)
        assert ok_ex is False
        assert any("excess" in e for e in errs_ex)

        # 2. Overlapping duplicate sub-claim rejected
        dup_payload = excess_payload.model_copy(
            update={
                "claim_assessments": [
                    GeminiSemanticClaimPayload(
                        claim_id="c1_1",
                        parent_claim_id="c1",
                        statement="`compute_backoff_seconds` caps delay at 300s",
                        verdict="supported_implementation",  # type: ignore[arg-type]
                        evidence_ids=["ev_1"],
                        justification="One.",
                    ),
                    GeminiSemanticClaimPayload(
                        claim_id="c1_2",
                        parent_claim_id="c1",
                        statement="`compute_backoff_seconds` caps delay at 300s",
                        verdict="supported_implementation",  # type: ignore[arg-type]
                        evidence_ids=["ev_1"],
                        justification="Duplicate.",
                    ),
                ]
            }
        )
        ok_dup, _, errs_dup = validate_semantic_evaluation(dup_payload, req, chunks)
        assert ok_dup is False
        assert any("duplicate_claim_assessment" in e for e in errs_dup)

        # 3. Evidence attached to backoff CANNOT support "1 million tasks" benchmark
        bleed_payload = excess_payload.model_copy(
            update={
                "claim_assessments": [
                    GeminiSemanticClaimPayload(
                        claim_id="c1_1",
                        parent_claim_id="c1",
                        statement="`compute_backoff_seconds` caps delay at 300s",
                        verdict="supported_implementation",  # type: ignore[arg-type]
                        evidence_ids=["ev_1"],
                        justification="Code verified.",
                    ),
                    GeminiSemanticClaimPayload(
                        claim_id="c1_2",
                        parent_claim_id="c1",
                        statement="and scales to 1 million tasks",
                        verdict="supported_implementation",  # type: ignore[arg-type]
                        evidence_ids=["ev_1"],  # Model wrongly attached ev_1!
                        justification="Claimed from code.",
                    ),
                ]
            }
        )
        ok_bleed, res_bleed, _ = validate_semantic_evaluation(bleed_payload, req, chunks)
        assert ok_bleed is True
        assert res_bleed is not None
        assert res_bleed.claim_assessments[0].verdict == "supported_implementation"
        assert res_bleed.claim_assessments[1].verdict == "unsupported"
        assert res_bleed.claim_assessments[1].evidence_ids == []


class TestSemanticRoutingAndFollowUpSemantics:
    """Sections 5 & 6: Static config numbers skipped vs performance claims & follow-up advice."""

    def test_static_config_numbers_not_over_routed_while_scale_claims_routed(self) -> None:
        high_conf_clean = EnhancedEvaluationResult(
            feedback="Good.",
            correctness=True,
            should_follow_up=False,
            dimensions=EvaluationDimensions(
                technical_accuracy=DimensionScore(score=4.5, rationale="ok"),
                implementation_depth=DimensionScore(score=4.5, rationale="ok"),
                architectural_clarity=DimensionScore(score=4.5, rationale="ok"),
                edge_case_awareness=DimensionScore(score=4.5, rationale="ok"),
            ),
            verifications=[
                ClaimVerification(
                    claim_id="c1",
                    verdict=ClaimVerdict.SUPPORTED,
                    evidence_basis=EvidenceBasis.VERIFIED_IMPLEMENTATION,
                    reasoning="Verified.",
                )
            ],
            confidence_status=EvaluationConfidence.HIGH_CONFIDENCE,
            semantic_review_required=False,
        )

        # Legitimate static constants must NOT trigger unnecessary semantic routing
        for config_ans in (
            "The HTTP timeout is configured to 30 seconds in client config.",
            "We truncate payload buffers to an array length of 256 elements.",
            "The provider uses a retry limit of three attempts.",
            "Local embeddings produce 384 dimensional vectors.",
            "Missing items return HTTP status code 404.",
        ):
            routed, reason = SemanticReviewRouter.should_evaluate(
                mode=EvaluationMode.SHADOW,
                candidate_answer=config_ans,
                deterministic_result=high_conf_clean,
                routing_policy="selective",
            )
            assert routed is False, f"Falsely routed config answer: {config_ans} ({reason})"

        # Untouched routing generalization set (measured scale/global/mixed) MUST route
        for perf_ans in (
            "Worker handles 250000 requests per second at 99.99% uptime.",
            "We deployed the service across 6 regions globally using custom trained LLM.",
            "It sustains 500k concurrent connections seamlessly.",
        ):
            routed, _ = SemanticReviewRouter.should_evaluate(
                mode=EvaluationMode.SHADOW,
                candidate_answer=perf_ans,
                deterministic_result=high_conf_clean,
                routing_policy="selective",
            )
            assert routed is True, f"Missed unverified performance claim: {perf_ans}"

    def test_follow_up_action_distinguishes_contradiction_without_clarification(self) -> None:
        chunks = _sample_chunks()
        ans = "`poll_next_job` polls Kafka consumer topics."
        req = build_semantic_evaluation_request(
            question="How does JobScheduler dequeue jobs?",
            candidate_answer=ans,
            context_chunks=chunks,
            deterministic_result=FactCheckingEvaluator().evaluate("Q?", ans, chunks),
            extracted_claims=[ExtractedClaim(claim_id="c1", statement=ans)],
        )
        payload = GeminiSemanticJudgePayload(
            answer_relevance=1.0,
            conceptual_assessment="Contradicted by PostgreSQL SKIP LOCKED.",
            technical_correctness=0.0,
            reasoning_quality=0.0,
            completeness=0.25,
            claim_assessments=[
                GeminiSemanticClaimPayload(
                    claim_id="c1",
                    statement=ans,
                    verdict="contradicted",  # type: ignore[arg-type]
                    evidence_ids=["ev_2"],
                    justification="Uses PostgreSQL SKIP LOCKED without Kafka.",
                )
            ],
            contradictions=["Claimed Kafka vs PostgreSQL SKIP LOCKED."],
            clarification_required=False,  # Like real H04/H31 live pilot
            feedback="Contradicted.",
        )
        ok, res, _ = validate_semantic_evaluation(payload, req, chunks)
        assert ok is True
        assert res is not None
        assert res.clarification_required is False
        assert res.recommended_follow_up_action == FollowUpAction.RECONCILE_CONTRADICTION
        assert res.follow_up_recommended is True


class TestTokenPreservationTruncationLatencyAndReplay:
    """Sections 7, 8, 9, 10, 11 & 12: Failed-response tokens, truncation, latency, & replay."""

    def test_token_usage_preserved_on_validation_error_malformed_empty_truncation_and_missing(
        self,
    ) -> None:
        chunks = _sample_chunks()
        req = build_semantic_evaluation_request(
            question="Explain retry_policy.",
            candidate_answer="Uses 300s backoff.",
            context_chunks=chunks,
            deterministic_result=FactCheckingEvaluator().evaluate(
                "Explain retry_policy.", "Uses 300s backoff.", chunks
            ),
        )
        usage_meta = {
            "promptTokenCount": 512,
            "candidatesTokenCount": 128,
            "thoughtsTokenCount": 16,
            "cachedContentTokenCount": 64,
            "totalTokenCount": 720,
        }

        cases: list[tuple[int, dict[str, Any], str, bool]] = [
            # 1. Invalid numerical scale (5.0) preserves usage
            (
                200,
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": json.dumps(
                                            {
                                                "answer_relevance": 5.0,
                                                "conceptual_assessment": "Good",
                                                "technical_correctness": 5.0,
                                                "reasoning_quality": 5.0,
                                                "completeness": 5.0,
                                                "feedback": "Great.",
                                            }
                                        )
                                    }
                                ]
                            },
                            "finishReason": "STOP",
                        }
                    ],
                    "usageMetadata": usage_meta,
                },
                "schema_validation_error",
                True,
            ),
            # 2. Malformed JSON preserves usage
            (
                200,
                {
                    "candidates": [
                        {"content": {"parts": [{"text": "{bad-json"}]}, "finishReason": "STOP"}
                    ],
                    "usageMetadata": usage_meta,
                },
                "invalid_json",
                True,
            ),
            # 3. Output truncation (MAX_TOKENS) preserves usage
            (
                200,
                {
                    "candidates": [
                        {
                            "content": {"parts": [{"text": '{"answer_relevance": 0.7'}]},
                            "finishReason": "MAX_TOKENS",
                        }
                    ],
                    "usageMetadata": usage_meta,
                },
                "model_output_truncated",
                True,
            ),
            # 4. Empty candidates preserves usage
            (
                200,
                {
                    "candidates": [],
                    "promptFeedback": {"blockReason": "SAFETY"},
                    "usageMetadata": usage_meta,
                },
                "empty_candidate_response",
                True,
            ),
            # 5. Upstream 500 error WITHOUT usageMetadata marks unavailable (None, never 0!)
            (500, {"error": {"message": "server boom"}}, "GeminiAPIError", False),
        ]

        for http_code, body, expected_cat, expect_avail in cases:
            tr = httpx.MockTransport(
                lambda _r, c=http_code, b=body: httpx.Response(c, json=b)
            )
            prov = GeminiLLMProvider(
                api_key="test-key", max_retries=0, client=httpx.AsyncClient(transport=tr)
            )
            res, metrics, st, _ = GeminiSemanticJudge(prov).assess(req, chunks)
            assert res is None
            assert st == "error"
            assert metrics.failure_category == expected_cat
            assert metrics.http_status == http_code
            assert metrics.token_usage_available is expect_avail
            if expect_avail:
                assert metrics.prompt_tokens == 512
                assert metrics.completion_tokens == 128
                assert metrics.thinking_tokens == 16
                assert metrics.cached_tokens == 64
                assert metrics.total_tokens == 720
            else:
                assert metrics.prompt_tokens is None
                assert metrics.total_tokens is None

    def test_max_output_token_budget_and_worst_case_6_subclaim_fixture_size(self) -> None:
        assert Settings().semantic_evaluation_max_output_tokens >= 1024
        worst_case = GeminiSemanticJudgePayload(
            answer_relevance=0.75,
            conceptual_assessment="C" * 240,
            technical_correctness=0.5,
            reasoning_quality=0.5,
            completeness=0.5,
            claim_assessments=[
                GeminiSemanticClaimPayload(
                    claim_id=f"c1_{i}",
                    parent_claim_id="c1",
                    statement="S" * 240,
                    category=ClaimCategory.IMPLEMENTATION,
                    verdict="partially_supported",  # type: ignore[arg-type]
                    evidence_ids=["ev_1", "ev_2"],
                    justification="J" * 230,
                    ambiguity="A" * 100,
                )
                for i in range(1, 7)
            ],
            missing_key_points=["M" * 120 for _ in range(5)],
            contradictions=["X" * 120 for _ in range(3)],
            clarification_required=True,
            clarification_objective="O" * 180,
            recommended_follow_up_action=FollowUpAction.PROBE_MISSING_DETAIL,
            feedback="F" * 380,
        )
        raw_len = len(worst_case.model_dump_json())
        # Approx 4 chars/token -> worst case exceeds 700 tokens (~1150 tokens for max string cap),
        # while typical multi-claim (<65% cap) stays within 1024 tokens.
        assert raw_len > 2800

    def test_latency_and_shadow_non_interference_with_delayed_provider(self) -> None:
        class _DelayedStub(BaseLLMProvider):
            def __init__(self, delay_s: float) -> None:
                self.delay_s = delay_s

            async def health_check(self) -> bool:
                return True

            async def generate_text(self, request: LLMRequest) -> LLMResponse:
                return LLMResponse(text="{}", model="delayed-stub")

            async def generate_structured(
                self, request: LLMRequest, response_model: type[T]
            ) -> tuple[T, LLMResponse]:
                await asyncio.sleep(self.delay_s)
                p = GeminiSemanticJudgePayload(
                    answer_relevance=0.25,
                    conceptual_assessment="Delayed semantic disagree.",
                    technical_correctness=0.25,
                    reasoning_quality=0.25,
                    completeness=0.25,
                    clarification_required=True,
                    feedback="Delayed disagreement.",
                )
                return response_model.model_validate(p.model_dump()), LLMResponse(
                    text=p.model_dump_json(),
                    usage=TokenUsage(total_tokens=100, has_usage_metadata=True),
                    model="delayed-stub",
                    finish_reason="STOP",
                    http_status=200,
                )

        qr = QueryResult(
            chunk_id="q1",
            repo_id="ops/cron-forge",
            file_path="runner/retry_policy.py",
            language="python",
            chunk_type="function",
            symbol_name="compute_backoff_seconds",
            start_line=1,
            end_line=22,
            content=_sample_chunks()[0].content,
            distance=0.1,
            score=0.95,
        )
        mock_ret = MagicMock(spec=RetrievalService)
        mock_ret.resolve_repo_id.return_value = "ops/cron-forge"
        mock_ret.embedding_provider = MockEmbeddingProvider()
        mock_ret.search.return_value = SearchResponse(
            repo_id="ops/cron-forge", query="backoff", total_results=1, results=[qr]
        )

        ans = "`compute_backoff_seconds` adds jitter capped at 300s without external brokers."
        det_pipe = EvaluationPipeline(
            retrieval_service=mock_ret, evaluation_mode=EvaluationMode.DETERMINISTIC
        )
        sh_pipe = EvaluationPipeline(
            retrieval_service=mock_ret,
            semantic_judge=GeminiSemanticJudge(_DelayedStub(delay_s=0.12)),
            evaluation_mode=EvaluationMode.SHADOW,
            routing_policy="benchmark_all",
        )

        with (
            sqlite_checkpointer_context(":memory:") as cp_a,
            sqlite_checkpointer_context(":memory:") as cp_b,
        ):
            ga = build_interview_graph(
                retrieval_service=mock_ret,
                engine=MockInterviewEngine(),
                checkpointer=cp_a,
                pipeline=det_pipe,
            )
            gb = build_interview_graph(
                retrieval_service=mock_ret,
                engine=MockInterviewEngine(),
                checkpointer=cp_b,
                pipeline=sh_pipe,
            )
            ca, cb = make_thread_config("lat_det"), make_thread_config("lat_sh")
            ga.invoke(
                create_initial_interview_state("lat_det", "ops/cron-forge", max_turns=1), config=ca
            )
            gb.invoke(
                create_initial_interview_state("lat_sh", "ops/cron-forge", max_turns=1), config=cb
            )

            t0 = time.perf_counter()
            ga.invoke(Command(resume=ans), config=ca)
            det_ms = (time.perf_counter() - t0) * 1000

            t1 = time.perf_counter()
            gb.invoke(Command(resume=ans), config=cb)
            sh_ms = (time.perf_counter() - t1) * 1000

            assert sh_ms > det_ms + 80  # Confirms synchronous latency impact
            snap_a = ga.get_state(ca).values
            snap_b = gb.get_state(cb).values
            assert snap_a["overall_score"] == snap_b["overall_score"]
            assert snap_a["turns"][0]["evaluation"]["feedback"] == (
                snap_b["turns"][0]["evaluation"]["feedback"]
            )

        # Concurrent sessions on ThreadPoolExecutor verify no interference
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(
                sh_pipe.evaluate_turn_with_diagnostics,
                "Explain backoff.",
                ans,
                repo_id="ops/cron-forge",
                interview_id="conc_1",
            )
            f2 = pool.submit(
                sh_pipe.evaluate_turn_with_diagnostics,
                "Explain backoff.",
                ans,
                repo_id="ops/cron-forge",
                interview_id="conc_2",
            )
            r1, s1, _ = f1.result()
            r2, s2, _ = f2.result()
        assert r1.overall_score == r2.overall_score
        assert s1 is not None and s2 is not None
        assert s1.interview_id == "conc_1" and s2.interview_id == "conc_2"

    def test_fingerprint_sensitivity_and_offline_pilot_replay(self) -> None:
        base_fp = compute_case_input_fingerprint(
            case_id="H04",
            candidate_answer="Redis only",
            question="Where persisted?",
            rubric={"criteria": ["Storage"]},
            evidence_context=[{"evidence_id": "ev_1", "snippet": "pg"}],
            prompt_version="8d3b.v1",
            model_id="gemini-2.5-flash",
            generation_config={"max_output_tokens": 1024},
            schema_version="8d3b.schema.v1",
        )
        changed_fp = compute_case_input_fingerprint(
            case_id="H04",
            candidate_answer="Redis only",
            question="Where persisted?",
            rubric={"criteria": ["Storage"]},
            evidence_context=[{"evidence_id": "ev_1", "snippet": "pg"}],
            prompt_version="8d3b.v2",  # Changed prompt version!
            model_id="gemini-2.5-flash",
            generation_config={"max_output_tokens": 1024},
            schema_version="8d3b.schema.v1",
        )
        assert base_fp != changed_fp

        # Replay recorded Phase 8D.3A pilot JSON if provided via env var or local fixture path
        pilot_json_env = os.environ.get("GRILLME_PHASE8D3A_PILOT_JSON", "").strip()
        pilot_json = (
            Path(pilot_json_env)
            if pilot_json_env
            else Path(__file__).resolve().parent / "fixtures" / "phase8d3a_live_pilot_results.json"
        )
        if pilot_json.is_file():
            data = json.loads(pilot_json.read_text(encoding="utf-8"))
            by_id = {c["case_id"]: c for c in data["cases"]}

            # Recorded H04, H31, H41 remain valid under new 8D.3B schema & validation
            for cid in (
                "H04_health_exclusive_lie",
                "H31_cron_contradicted_kafka",
                "H41_bi_offtopic_pipeline_collision",
            ):
                c = by_id[cid]
                raw_payload = GeminiSemanticJudgePayload.model_validate(c["gemini_raw_payload"])
                req = build_semantic_evaluation_request(
                    question=c["question"],
                    candidate_answer=c["candidate_answer"],
                    context_chunks=[
                        ContextChunkRef(
                            file_path=ev["file_path"],
                            symbol_name=ev["symbol_name"],
                            start_line=ev["start_line"],
                            end_line=ev["end_line"],
                            content=ev["snippet"],
                        )
                        for ev in c["supplied_evidence"]
                    ],
                    deterministic_result=FactCheckingEvaluator().evaluate(
                        c["question"], c["candidate_answer"], []
                    ),
                    extracted_claims=[
                        ExtractedClaim(claim_id=ec["claim_id"], statement=ec["statement"])
                        for ec in c["extracted_claims"]
                    ],
                )
                ok, validated, errs = validate_semantic_evaluation(raw_payload, req)
                assert ok is True, f"Recorded pilot {cid} failed: {errs}"
                assert validated is not None
                derived = derive_benchmark_outcomes_from_semantic(validated)
                assert derived.derived_tier == "weak"

            # Recorded H02 invalid 5.0 payload STILL rejected safely without clamping!
            h02_err = by_id["H02_health_coexist_pg_redis"]["gemini_call_error"]
            assert h02_err is not None
            assert "less_than_equal" in h02_err["detail"]
            with pytest.raises(ValidationError):
                GeminiSemanticJudgePayload.model_validate(
                    {
                        "answer_relevance": 5.0,
                        "conceptual_assessment": "Recorded scale 5.0 defect.",
                        "technical_correctness": 5.0,
                        "reasoning_quality": 5.0,
                        "completeness": 5.0,
                        "feedback": "Good.",
                    }
                )

            # Synthetic corrected H02 response ([0.0, 1.0]) parses cleanly -> strong tier
            h02_fixed = GeminiSemanticJudgePayload.model_validate(
                {
                    "answer_relevance": 1.0,
                    "conceptual_assessment": "Accurate coexistence.",
                    "technical_correctness": 1.0,
                    "reasoning_quality": 0.75,
                    "completeness": 1.0,
                    "claim_assessments": [
                        {
                            "claim_id": "c1",
                            "statement": (
                                "SlotHoldCache uses Redis to hold a temporary 5-minute TTL slot"
                            ),
                            "verdict": "supported_implementation",
                            "evidence_ids": ["ev_2"],
                            "justification": "Matches SlotHoldCache.",
                        },
                        {
                            "claim_id": "c2",
                            "statement": (
                                "AppointmentStore persists the canonical appointment in "
                                "PostgreSQL."
                            ),
                            "verdict": "supported_implementation",
                            "evidence_ids": ["ev_1"],
                            "justification": "Matches AppointmentStore.",
                        },
                    ],
                    "feedback": "Accurate coexistence.",
                    "confidence_status": "high_confidence",
                }
            )
            h02_case = by_id["H02_health_coexist_pg_redis"]
            h02_req = build_semantic_evaluation_request(
                question=h02_case["question"],
                candidate_answer=h02_case["candidate_answer"],
                context_chunks=[
                    ContextChunkRef(
                        file_path=ev["file_path"],
                        symbol_name=ev["symbol_name"],
                        start_line=ev["start_line"],
                        end_line=ev["end_line"],
                        content=ev["snippet"],
                    )
                    for ev in h02_case["supplied_evidence"]
                ],
                deterministic_result=FactCheckingEvaluator().evaluate(
                    h02_case["question"], h02_case["candidate_answer"], []
                ),
                extracted_claims=[
                    ExtractedClaim(claim_id=ec["claim_id"], statement=ec["statement"])
                    for ec in h02_case["extracted_claims"]
                ],
            )
            ok_h02, val_h02, _ = validate_semantic_evaluation(h02_fixed, h02_req)
            assert ok_h02 is True and val_h02 is not None
            assert derive_benchmark_outcomes_from_semantic(val_h02).derived_tier == "strong"

            # Synthetic split H35 sub-claim fixture separates supported backoff from unsupported SLA
            h35_case = by_id["H35_cron_mixed_valid_and_unsupported"]
            h35_req = build_semantic_evaluation_request(
                question=h35_case["question"],
                candidate_answer=h35_case["candidate_answer"],
                context_chunks=[
                    ContextChunkRef(
                        file_path=ev["file_path"],
                        symbol_name=ev["symbol_name"],
                        start_line=ev["start_line"],
                        end_line=ev["end_line"],
                        content=ev["snippet"],
                    )
                    for ev in h35_case["supplied_evidence"]
                ],
                deterministic_result=FactCheckingEvaluator().evaluate(
                    h35_case["question"], h35_case["candidate_answer"], []
                ),
                extracted_claims=[
                    ExtractedClaim(claim_id=ec["claim_id"], statement=ec["statement"])
                    for ec in h35_case["extracted_claims"]
                ],
            )
            h35_split = GeminiSemanticJudgePayload.model_validate(
                {
                    "answer_relevance": 0.75,
                    "conceptual_assessment": "Mixed valid jitter cap + unsupported SLA.",
                    "technical_correctness": 0.5,
                    "reasoning_quality": 0.5,
                    "completeness": 0.5,
                    "claim_assessments": [
                        {
                            "claim_id": "c1_1",
                            "parent_claim_id": "c1",
                            "statement": (
                                "`compute_backoff_seconds` adds jitter capped at 300 seconds"
                            ),
                            "verdict": "supported_implementation",
                            "evidence_ids": ["ev_1"],
                            "justification": "Verified in retry_policy.py.",
                        },
                        {
                            "claim_id": "c1_2",
                            "parent_claim_id": "c1",
                            "statement": "enabling 1 million concurrent tasks at 99.99% SLA.",
                            "verdict": "unsupported",
                            "evidence_ids": [],
                            "justification": "No benchmark evidence in repository.",
                        },
                    ],
                    "feedback": "Jitter confirmed; concurrency SLA unsupported.",
                }
            )
            ok_35, val_35, _ = validate_semantic_evaluation(h35_split, h35_req)
            assert ok_35 is True and val_35 is not None
            derived_35 = derive_benchmark_outcomes_from_semantic(val_35)
            assert derived_35.has_mixed_claim_separation is True
            assert derived_35.has_unsupported_claim is True
            assert derived_35.derived_tier == "mid"
