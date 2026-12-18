"""Phase 8D.1 regression tests for evaluation correctness and Hybrid AI foundation."""

from __future__ import annotations

from pathlib import Path

from backend.app.core.config import Settings
from backend.app.evaluation import (
    ClaimVerdict,
    DeterministicEvaluationStrategy,
    EnhancedEvaluationResult,
    EvaluationConfidence,
    EvaluationMode,
    EvaluationStrategy,
    FactCheckingEvaluator,
    SemanticClaimAssessment,
    SemanticEvaluationRequest,
    SemanticEvaluationResult,
    SemanticReviewReason,
    build_semantic_evaluation_request,
    extract_deterministic_claims,
)
from backend.app.evaluation.models import EvidenceBasis
from backend.app.intelligence.blueprint import InterviewStage
from backend.app.intelligence.cache import ProfileCache
from backend.app.intelligence.diversity import InvestigationAngle
from backend.app.intelligence.models import ModuleSummary, RepositoryKnowledgeProfile
from backend.app.interview.checkpointer import sqlite_checkpointer_context
from backend.app.interview.engine.models import ContextChunkRef, EvaluationRubric
from backend.app.interview.state import create_initial_interview_state
from backend.app.rag.embeddings.local import LocalEmbeddingProvider
from backend.app.rag.embeddings.mock import MockEmbeddingProvider


def _multi_tech_chunks() -> list[ContextChunkRef]:
    return [
        ContextChunkRef(
            file_path="app/storage/orders_repo.py",
            start_line=10,
            end_line=40,
            symbol_name="OrdersRepository",
            content=(
                "class OrdersRepository:\n"
                "    def save_order(self, conn, order_id: str, total_cents: int):\n"
                "        # PostgreSQL primary persistent order ledger\n"
                "        conn.execute('INSERT INTO orders (id, total_cents) VALUES (%s, %s)', "
                "(order_id, total_cents))\n"
            ),
            language="python",
            score=0.92,
        ),
        ContextChunkRef(
            file_path="app/cache/inventory_cache.py",
            start_line=1,
            end_line=28,
            symbol_name="InventoryCache",
            content=(
                "import redis\n"
                "class InventoryCache:\n"
                "    def acquire_lock(self, sku: str, ttl_seconds: int = 15) -> bool:\n"
                "        key = f'lock:{sku}'\n"
                "        return bool(self.client.set(key, '1', nx=True, ex=ttl_seconds))\n"
            ),
            language="python",
            score=0.89,
        ),
        ContextChunkRef(
            file_path="app/events/producer.py",
            start_line=5,
            end_line=25,
            symbol_name="OrderEventProducer",
            content=(
                "class OrderEventProducer:\n"
                "    def publish_order_created(self, order_id: str) -> None:\n"
                "        self.kafka_producer.send('orders.created', {'order_id': order_id})\n"
            ),
            language="python",
            score=0.86,
        ),
        ContextChunkRef(
            file_path="app/auth/security.py",
            start_line=1,
            end_line=35,
            symbol_name="verify_user_jwt",
            content=(
                "def verify_user_jwt(token: str) -> dict:\n"
                "    return decode_jwt(token)\n\n"
                "def verify_webhook_hmac(payload: bytes, signature: str) -> bool:\n"
                "    return compare_hmac(payload, signature)\n"
            ),
            language="python",
            score=0.85,
        ),
        ContextChunkRef(
            file_path="app/api/checkout.py",
            start_line=1,
            end_line=30,
            symbol_name="process_checkout",
            content=(
                "def process_checkout(repo, cache, producer, req):\n"
                "    lock = cache.acquire_lock(req.sku)\n"
                "    repo.save_order(req.order_id, req.total_cents)\n"
                "    producer.publish_order_created(req.order_id)\n"
            ),
            language="python",
            score=0.90,
        ),
    ]


class TestPhase8D1EvaluationFoundation:
    """Covers all 20 deterministic correctness & Hybrid AI contract requirements."""

    def setup_method(self) -> None:
        self.evaluator = FactCheckingEvaluator()
        self.chunks = _multi_tech_chunks()

    def test_01_postgres_and_redis_cache_coexistence(self) -> None:
        ev = self.evaluator.evaluate(
            question="How do PostgreSQL and Redis divide responsibilities in order processing?",
            candidate_answer=(
                "PostgreSQL persists canonical order records in OrdersRepository while Redis holds "
                "ephemeral TTL inventory locks in InventoryCache."
            ),
            context_chunks=self.chunks,
        )
        assert ev.discrepancies == []
        assert all(v.verdict != ClaimVerdict.CONTRADICTED for v in ev.verifications)
        assert ev.grounded_in_evidence is True
        assert ev.overall_score >= 7.0

    def test_02_postgres_and_kafka_events_coexistence(self) -> None:
        ev = self.evaluator.evaluate(
            question="How are persisted orders communicated to downstream consumers?",
            candidate_answer=(
                "OrdersRepository writes orders to PostgreSQL and OrderEventProducer publishes "
                "async domain events to Kafka."
            ),
            context_chunks=self.chunks,
        )
        assert ev.discrepancies == []
        assert ev.grounded_in_evidence is True
        assert ev.overall_score >= 7.0

    def test_03_sqlite_local_dev_vs_postgres_prod_coexistence(self) -> None:
        ev = self.evaluator.evaluate(
            question="How is storage configured across local testing and production?",
            candidate_answer=(
                "SQLite is used locally for fast tests, while production uses PostgreSQL "
                "in OrdersRepository."
            ),
            context_chunks=[self.chunks[0]],
        )
        assert ev.discrepancies == []
        assert ev.grounded_in_evidence is True

    def test_04_multiple_component_auth_roles_coexistence(self) -> None:
        ev = self.evaluator.evaluate(
            question="How do user requests and incoming webhooks authenticate?",
            candidate_answer=(
                "User endpoints validate JWT via verify_user_jwt while payment webhooks "
                "validate HMAC signatures via verify_webhook_hmac."
            ),
            context_chunks=self.chunks,
        )
        assert ev.discrepancies == []
        assert ev.grounded_in_evidence is True
        assert ev.overall_score >= 7.5

    def test_05_explicit_negation_rejected_tech(self) -> None:
        ev = self.evaluator.evaluate(
            question="Why was Kafka chosen for asynchronous domain events?",
            candidate_answer=(
                "OrderEventProducer uses Kafka directly rather than operating RabbitMQ for "
                "asynchronous domain events."
            ),
            context_chunks=self.chunks,
        )
        assert ev.discrepancies == []

    def test_06_contraction_negations(self) -> None:
        for ans in (
            "We don't use MongoDB; OrdersRepository persists orders in PostgreSQL.",
            "Redis isn't our primary database; InventoryCache only uses it for TTL locks.",
        ):
            ev = self.evaluator.evaluate(
                question="What storage engines does checkout use?",
                candidate_answer=ans,
                context_chunks=self.chunks,
            )
            assert ev.discrepancies == [], f"Unexpected contradiction for: {ans}"

    def test_07_passive_and_temporal_negations(self) -> None:
        for ans in (
            "MongoDB is not used anywhere in OrdersRepository.",
            "We did not originally use Kafka before adding OrderEventProducer.",
        ):
            ev = self.evaluator.evaluate(
                question="Clarify what persistence and messaging systems are present.",
                candidate_answer=ans,
                context_chunks=self.chunks,
            )
            assert ev.discrepancies == [], f"Unexpected contradiction for: {ans}"

    def test_08_hypothetical_future_proposal(self) -> None:
        ev = self.evaluator.evaluate(
            question="How would you evolve messaging if throughput grows significantly?",
            candidate_answer="We could introduce RabbitMQ or partition Kafka topics in the future.",
            context_chunks=[self.chunks[0]],
        )
        assert ev.discrepancies == []
        assert any(c.polarity == "conditional" for c in ev.claims)

    def test_09_self_correction_reconciles_earlier_mistake(self) -> None:
        claims = extract_deterministic_claims(
            "I previously said Redis, but I meant PostgreSQL persists canonical orders."
        )
        assert any(c.is_retracted for c in claims)
        ev = self.evaluator.evaluate(
            question="Where are canonical order records stored?",
            candidate_answer=(
                "I previously said Redis, but I meant PostgreSQL persists canonical "
                "orders via OrdersRepository."
            ),
            context_chunks=self.chunks,
        )
        assert ev.discrepancies == []
        assert SemanticReviewReason.NEGATION_OR_CONTRAST_AMBIGUITY in ev.semantic_review_reasons

    def test_10_exclusive_database_lie_is_still_contradicted(self) -> None:
        ev = self.evaluator.evaluate(
            question="Where are order records stored?",
            candidate_answer="Order records are persisted exclusively in Redis.",
            context_chunks=self.chunks,
        )
        assert len(ev.discrepancies) >= 1
        assert ev.grounded_in_evidence is False
        assert ev.should_follow_up is True

    def test_11_mixed_correct_and_contradicted_claims_independent(self) -> None:
        ev = self.evaluator.evaluate(
            question="Walk through `process_checkout` persistence and cache behavior.",
            candidate_answer=(
                "process_checkout invokes save_order to persist orders. "
                "We also persist all order history in MongoDB."
            ),
            context_chunks=self.chunks,
        )
        verdicts = {v.verdict for v in ev.verifications}
        assert ClaimVerdict.SUPPORTED in verdicts
        assert ClaimVerdict.CONTRADICTED in verdicts
        assert ev.grounded_in_evidence is False
        assert ev.should_follow_up is True
        assert ev.confidence_status == EvaluationConfidence.SEMANTIC_REVIEW_REQUIRED
        assert SemanticReviewReason.MIXED_CORRECT_AND_INCORRECT in ev.semantic_review_reasons

    def test_12_partial_uncertainty_with_concrete_claim(self) -> None:
        ev = self.evaluator.evaluate(
            question="How does order event emission handle retries?",
            candidate_answer=(
                "I'm unsure about the retry policy, but OrderEventProducer publishes "
                "order created events through Kafka."
            ),
            context_chunks=self.chunks,
        )
        assert ev.discrepancies == []
        uncertain_claims = [c for c in ev.claims if c.polarity == "uncertain"]
        supported = [v for v in ev.verifications if v.verdict == ClaimVerdict.SUPPORTED]
        assert len(uncertain_claims) >= 1
        assert len(supported) >= 1

    def test_13_pure_uncertainty_never_grounded_in_evidence(self) -> None:
        ev = self.evaluator.evaluate(
            question="How does process_checkout trigger downstream order events?",
            candidate_answer=(
                "Honestly I don't know how process_checkout triggers downstream order events."
            ),
            context_chunks=self.chunks,
        )
        assert ev.grounded_in_evidence is False
        assert ev.should_follow_up is True
        assert ev.overall_score < 5.0
        assert all(
            v.evidence_basis != EvidenceBasis.VERIFIED_IMPLEMENTATION
            for v in ev.verifications
        )

    def test_14_off_topic_single_word_collision_rejected(self) -> None:
        rubric = EvaluationRubric(
            stage=InterviewStage.IMPLEMENTATION_INVESTIGATION.value,
            investigation_angle=InvestigationAngle.IMPLEMENTATION_MECHANICS.value,
            criteria=[
                "Explain process_checkout coordination across inventory locks and order save."
            ],
            applicable_dimensions=["technical_accuracy", "implementation_depth"],
        )
        ev = self.evaluator.evaluate(
            question="How does `process_checkout` coordinate inventory locks and order creation?",
            candidate_answer=(
                "We store vertex coordinate buffers and execute triangle shader passes "
                "on the 3D scene camera."
            ),
            context_chunks=self.chunks,
            rubric=rubric,
        )
        assert ev.grounded_in_evidence is False
        assert ev.should_follow_up is True
        assert ev.overall_score <= 3.5

    def test_15_local_embedding_paraphrase_relevance_without_forging_grounding(self) -> None:
        local_emb = LocalEmbeddingProvider()
        mock_emb = MockEmbeddingProvider()

        question = "Why was this order processing service built and who benefits from it?"
        paraphrase = "Shoppers complete purchases reliably without overselling scarce items."

        ev_local = FactCheckingEvaluator(embedding_provider=local_emb).evaluate(
            question=question,
            candidate_answer=paraphrase,
            context_chunks=[],
        )
        ev_mock = FactCheckingEvaluator(embedding_provider=mock_emb).evaluate(
            question=question,
            candidate_answer=paraphrase,
            context_chunks=[],
        )
        assert ev_local.relevance_similarity is not None
        assert ev_local.relevance_similarity >= 0.25
        assert ev_mock.relevance_similarity is None
        # Relevance similarity must never fabricate implementation grounding.
        assert ev_local.grounded_in_evidence is False
        assert ev_local.overall_score >= 5.0

    def test_16_confidence_status_does_not_inflate_scores(self) -> None:
        ev = self.evaluator.evaluate(
            question="How does OrdersRepository save orders?",
            candidate_answer=(
                "OrdersRepository stores records using a SQLite local config only in tests "
                "while caching in Redis."
            ),
            context_chunks=[self.chunks[0]],
        )
        # Missing Redis in the sole Postgres chunk should raise semantic review flag,
        # never fabricate a contradiction or boost scores artificially.
        assert ev.confidence_status == EvaluationConfidence.SEMANTIC_REVIEW_REQUIRED
        assert (
            SemanticReviewReason.COEXISTING_TECH_NEEDS_SEMANTIC_CHECK
            in ev.semantic_review_reasons
        )
        assert ev.overall_score <= 8.0

    def test_17_hybrid_contracts_bounded_and_typed(self) -> None:
        long_chunks = [
            ContextChunkRef(
                file_path=f"app/mod_{i}.py",
                start_line=1,
                end_line=20,
                symbol_name=f"fn_{i}",
                content="x = 1\n" * 400,
                language="python",
            )
            for i in range(10)
        ]
        ev = self.evaluator.evaluate(
            question="Explain fn_0.",
            candidate_answer="fn_0 initializes x cleanly.",
            context_chunks=long_chunks,
        )
        req = build_semantic_evaluation_request(
            question="Explain fn_0.",
            candidate_answer="fn_0 initializes x cleanly.",
            context_chunks=long_chunks,
            deterministic_result=ev,
            relevant_history=[{"turn": i, "summary": "z" * 600} for i in range(8)],
            repository_version={"content_hash": "abc123", "index_fingerprint": "fp1"},
        )
        assert isinstance(req, SemanticEvaluationRequest)
        assert len(req.selected_evidence) == 6
        assert len(req.evidence_ids) == 6
        assert len(req.relevant_history) == 4
        assert all(len(item["snippet"]) <= 800 for item in req.selected_evidence)

        sem_res = SemanticEvaluationResult(
            answer_relevance=0.9,
            conceptual_correctness=0.85,
            technical_reasoning_quality=0.8,
            claim_assessments=[
                SemanticClaimAssessment(
                    statement="fn_0 initializes x",
                    verdict=ClaimVerdict.SUPPORTED,
                    evidence_basis=EvidenceBasis.VERIFIED_IMPLEMENTATION,
                    evidence_ids=["ev_1"],
                    explanation="Matches mod_0.py.",
                )
            ],
            evidence_references=["ev_1"],
            candidate_facing_feedback="Concise and accurate.",
            confidence_status=EvaluationConfidence.HIGH_CONFIDENCE,
        )
        assert sem_res.answer_relevance == 0.9

    def test_18_strategy_and_config_default_deterministic(self) -> None:
        settings = Settings()
        assert settings.evaluation_mode == EvaluationMode.DETERMINISTIC.value

        strategy: EvaluationStrategy = DeterministicEvaluationStrategy(self.evaluator)
        assert strategy.mode == EvaluationMode.DETERMINISTIC
        res = strategy.evaluate(
            question="What does process_checkout do?",
            candidate_answer=(
                "process_checkout acquires an inventory lock and saves the order in PostgreSQL."
            ),
            context_chunks=self.chunks,
        )
        assert res.evaluation_mode == EvaluationMode.DETERMINISTIC
        assert res.grounded_in_evidence is True

    def test_19_historical_result_and_checkpoint_backward_compatibility(self) -> None:
        legacy_payload = {
            "feedback": "Good explanation.",
            "correctness": True,
            "strengths": ["Accurate"],
            "weaknesses": [],
            "suggested_improvements": [],
            "should_follow_up": False,
            "technical_accuracy": 8.0,
            "codebase_grounding": 10.0,
            "reasoning_and_depth": 8.0,
            "overall_score": 8.4,
            "grounded_in_evidence": True,
            "confidence_score": 1.0,
            "claims": [
                {
                    "claim_id": "c1",
                    "statement": "OrdersRepository inserts into orders",
                    "category": "implementation",
                }
            ],
        }
        restored = EnhancedEvaluationResult.model_validate(legacy_payload)
        assert restored.confidence_status == EvaluationConfidence.HIGH_CONFIDENCE
        assert restored.evaluation_mode == EvaluationMode.DETERMINISTIC
        assert restored.claims[0].polarity == "affirmative"

        with sqlite_checkpointer_context(":memory:") as cp:
            cfg = {"configurable": {"thread_id": "legacy_compat_thread", "checkpoint_ns": ""}}
            init = create_initial_interview_state("legacy_compat_thread", "org/legacy-repo")
            cp.put(
                cfg,  # type: ignore[arg-type]
                {
                    "v": 1,
                    "id": "cp1",
                    "ts": "2026-01-01T00:00:00Z",
                    "channel_values": dict(init),
                    "channel_versions": {},
                    "versions_seen": {},
                    "updated_channels": [],
                },
                {"source": "input", "step": 0, "parents": {}},
                {},
            )
            restored_tuple = cp.get_tuple(cfg)  # type: ignore[arg-type]
            assert restored_tuple is not None
            assert restored_tuple.checkpoint["channel_values"]["repo_id"] == "org/legacy-repo"

    def test_20_profile_cache_version_pinning_preserved(self, tmp_path: Path) -> None:
        cache = ProfileCache(cache_dir=tmp_path / "profiles")
        profile = RepositoryKnowledgeProfile(
            repo_id="org/app",
            project_name="App",
            purpose="Order checkout engine.",
            problem_statement="Handles orders safely without overselling.",
            system_architecture="Layered service architecture with PostgreSQL and Redis.",
            key_modules=[
                ModuleSummary(
                    file_path="a.py",
                    purpose="Persist canonical orders",
                    key_symbols=["save_order"],
                )
            ],
            evidence_references=["a.py::save_order"],
            generated_at="2026-12-17T00:00:00Z",
            content_hash="sha256_v1",
        )
        cache.set(profile)
        cache.bind_version("org/app", "sha256_v1", index_fingerprint="fp_v1")

        # Matching version succeeds
        matched = cache.get_verified(
            "org/app",
            expected_content_hash="sha256_v1",
            expected_index_fingerprint="fp_v1",
        )
        assert matched is not None
        assert matched.content_hash == "sha256_v1"

        # Mismatched fingerprint is rejected cleanly
        stale = cache.get_verified(
            "org/app",
            expected_content_hash="sha256_v1",
            expected_index_fingerprint="fp_v2",
        )
        assert stale is None
