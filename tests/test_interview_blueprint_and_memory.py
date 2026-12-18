"""Offline unit and integration tests for Phase 7C:

- Adaptive Interview Blueprint Generator
- Concept Coverage Tracker
- Conversation Memory Controller (including SQLite checkpoint persistence)
- Diversity & Repetition Controller
- Adaptive Progression Controller
- LangGraph & InterviewService integration
"""

from pathlib import Path
from unittest.mock import MagicMock

from langgraph.types import Command
from starlette.testclient import TestClient

from backend.app.ingestion.models import CodeChunk
from backend.app.intelligence.blueprint import (
    HYBRID_STAGE_ORDER,
    InterviewBlueprintGenerator,
    InterviewStage,
)
from backend.app.intelligence.cache import ProfileCache
from backend.app.intelligence.coverage import (
    ConceptCoverageTracker,
    ConceptStatus,
    UnderstandingStatus,
    is_substantive_answer,
)
from backend.app.intelligence.dependencies import get_profile_cache
from backend.app.intelligence.diversity import (
    DiversityController,
    InvestigationAngle,
    compute_objective_similarity,
)
from backend.app.intelligence.memory import (
    ConversationMemoryController,
    resolve_question_concept_alignment,
)
from backend.app.intelligence.models import (
    DataFlowSummary,
    DecisionSummary,
    ModuleSummary,
    RepositoryKnowledgeProfile,
)
from backend.app.intelligence.progression import AdaptiveProgressionController
from backend.app.interview.checkpointer import (
    SQLiteCheckpointerManager,
    make_thread_config,
    sqlite_checkpointer_context,
)
from backend.app.interview.dependencies import (
    get_checkpointer_manager,
    get_interview_engine,
)
from backend.app.interview.engine.mock import MockInterviewEngine
from backend.app.interview.engine.models import (
    ContextChunkRef,
    EvaluationRubric,
    GeneratedQuestion,
)
from backend.app.interview.graph import build_interview_graph
from backend.app.interview.services.interview_service import InterviewService
from backend.app.interview.state import create_initial_interview_state
from backend.app.main import app
from backend.app.rag.dependencies import get_embedding_provider, get_vector_store
from backend.app.rag.embeddings.mock import MockEmbeddingProvider
from backend.app.rag.models import QueryResult, SearchResponse
from backend.app.rag.services.indexing_service import IndexingService
from backend.app.rag.services.retrieval_service import RetrievalService
from backend.app.rag.vector_store.base import VectorRecord
from backend.app.rag.vector_store.chroma_store import ChromaVectorStore


def _make_rich_profile(repo_id: str = "acme/rag-coach") -> RepositoryKnowledgeProfile:
    """Construct a realistic multi-component RepositoryKnowledgeProfile."""
    return RepositoryKnowledgeProfile(
        repo_id=repo_id,
        project_name="RAG Coach",
        purpose="Conducts repository-grounded technical interviews for software engineers.",
        problem_statement=(
            "Generic interview prep tools cannot verify candidate claims "
            "against their own codebases."
        ),
        core_functionality=[
            "JWT authentication for API endpoints",
            "ChromaDB vector storage and semantic retrieval",
            "LangGraph stateful interview orchestration",
        ],
        target_audience="Backend & Full-stack Software Engineers",
        tech_stack=["Python 3.11", "FastAPI", "LangGraph", "ChromaDB", "SQLite"],
        system_architecture=(
            "Layered FastAPI service routing authenticated requests into LangGraph "
            "orchestration backed by ChromaDB RAG retrieval and SQLite checkpoints."
        ),
        key_modules=[
            ModuleSummary(
                file_path="app/api/auth.py",
                purpose="Validates JWT tokens and enforces route authorization",
                key_symbols=["verify_jwt_token", "AuthMiddleware"],
                dependencies=["fastapi", "pyjwt"],
            ),
            ModuleSummary(
                file_path="app/rag/vector_store.py",
                purpose="Manages ChromaDB persistent collections and similarity search",
                key_symbols=["ChromaVectorStore", "query_chunks"],
                dependencies=["chromadb"],
            ),
            ModuleSummary(
                file_path="app/rag/retriever.py",
                purpose="Coordinates query embedding and vector_store lookups",
                key_symbols=["RetrievalService", "search"],
                dependencies=["app.rag.vector_store", "onnxruntime"],
            ),
            ModuleSummary(
                file_path="app/orchestrator/graph.py",
                purpose="Compiles LangGraph state machine using retriever and SQLite checkpointer",
                key_symbols=["build_interview_graph", "node_evaluate"],
                dependencies=["langgraph", "app.rag.retriever"],
            ),
            ModuleSummary(
                file_path="app/api/routes.py",
                purpose="Exposes interview REST endpoints protected by auth middleware",
                key_symbols=["create_interview", "submit_answer"],
                dependencies=["fastapi", "app.api.auth", "app.orchestrator.graph"],
            ),
        ],
        data_flows=[
            DataFlowSummary(
                flow_name="Authenticated Interview Turn Flow",
                description=(
                    "Auth validates token, routes call graph, graph queries retriever and "
                    "vector_store, and checkpoints state to SQLite."
                ),
                entry_point="POST /api/interviews/{id}/answer",
                stages=[
                    "app/api/auth.py verification",
                    "app/api/routes.py handler",
                    "app/orchestrator/graph.py transition",
                    "app/rag/retriever.py lookup",
                    "app/rag/vector_store.py ChromaDB query",
                ],
            )
        ],
        engineering_decisions=[
            DecisionSummary(
                decision="Use ChromaDB embedded persistence instead of external vector cluster",
                rationale="Eliminates operational overhead for local single-node deployments.",
                trade_offs=["Limited horizontal scaling across multiple backend replicas"],
            ),
            DecisionSummary(
                decision="Use LangGraph with SQLite checkpointer for interview state",
                rationale="Supports deterministic pause/resume interrupts across process restarts.",
                trade_offs=["Single-writer locking under high concurrent write throughput"],
            ),
        ],
        known_limitations=[
            "SQLite checkpointer limits concurrent multi-instance writes",
            "No token revocation list implemented for JWT logout",
        ],
        evidence_references=[
            "app/api/auth.py:verify_jwt_token",
            "app/rag/vector_store.py:ChromaVectorStore",
            "app/rag/retriever.py:RetrievalService",
            "app/orchestrator/graph.py:build_interview_graph",
            "app/api/routes.py:submit_answer",
        ],
        generated_at="2026-12-14T08:00:00Z",
        content_hash="deadbeef1234567890abcdef",
        confidence_score=0.92,
        verified_facts=[
            "app/api/auth.py validates JWTs via verify_jwt_token",
            "app/orchestrator/graph.py depends on app/rag/retriever.py",
        ],
        inferences=["Designed primarily for single-tenant developer coaching"],
        unknown_areas=["Production TLS termination setup is not present in repo"],
    )


def _make_incomplete_profile(repo_id: str = "acme/minimal-repo") -> RepositoryKnowledgeProfile:
    """Construct a minimal, incomplete profile with missing fields."""
    return RepositoryKnowledgeProfile(
        repo_id=repo_id,
        project_name="Minimal Repo",
        purpose="",
        problem_statement="",
        core_functionality=[],
        tech_stack=[],
        system_architecture="",
        key_modules=[],
        data_flows=[],
        engineering_decisions=[],
        known_limitations=[],
        evidence_references=[],
        generated_at="2026-12-14T08:00:00Z",
        content_hash="0000111122223333",
        confidence_score=0.3,
        verified_facts=[],
        inferences=[],
        unknown_areas=[],
    )


class TestInterviewBlueprintGenerator:
    """Tests for deterministic, evidence-grounded InterviewBlueprint generation."""

    def test_blueprint_from_rich_profile_preserves_order_relationships_and_evidence(self) -> None:
        profile = _make_rich_profile()
        generator = InterviewBlueprintGenerator()
        bp = generator.generate_from_profile(profile)

        assert bp.repo_id == "acme/rag-coach"
        assert bp.content_hash == profile.content_hash
        assert bp.is_sparse_fallback is False
        assert bp.project_name == "RAG Coach"

        # Hybrid 5-stage ordering must be strictly preserved
        assert [s.stage for s in bp.stages] == list(HYBRID_STAGE_ORDER)
        concept_orders = [bp.get_concept(cid) for cid in bp.suggested_investigation_order]
        assert all(c is not None for c in concept_orders)
        stage_numbers = [c.stage.order for c in concept_orders if c is not None]
        assert stage_numbers == sorted(stage_numbers)

        # Evidence integrity: verified facts, inferences, and unknowns preserved distinctly
        assert "app/api/auth.py validates JWTs via verify_jwt_token" in bp.verified_facts
        assert "Designed primarily for single-tenant developer coaching" in bp.reasonable_inferences
        assert "Production TLS termination setup is not present in repo" in bp.unknown_areas

        # Project specificity: data flow links multiple interconnected modules (not isolated)
        flow_concepts = [c for c in bp.concepts if c.concept_id.startswith("stage2_flow_")]
        assert len(flow_concepts) == 1
        flow_c = flow_concepts[0]
        assert "app/api/auth.py" in flow_c.relevant_modules
        assert "app/orchestrator/graph.py" in flow_c.relevant_modules
        assert "app/rag/retriever.py" in flow_c.relevant_modules
        assert any("POST /api/interviews/{id}/answer" in ev for ev in flow_c.evidence_references)

        # Stage 4 implementation concepts depend on Stage 2 architecture/flow concepts
        impl_concepts = bp.get_concepts_for_stage(InterviewStage.IMPLEMENTATION_INVESTIGATION)
        assert len(impl_concepts) == 5
        for impl_c in impl_concepts:
            assert len(impl_c.dependencies) >= 1
            assert any(dep.startswith("stage2_") for dep in impl_c.dependencies)

    def test_blueprint_handles_incomplete_profile_without_fabricating(self) -> None:
        profile = _make_incomplete_profile()
        bp = InterviewBlueprintGenerator().generate_from_profile(profile)

        assert bp.is_sparse_fallback is True
        assert len(bp.stages) == 5
        assert len(bp.concepts) >= 3
        assert any("purpose statement is missing" in u.lower() for u in bp.unknown_areas)
        assert any("problem statement is missing" in u.lower() for u in bp.unknown_areas)
        s1 = bp.get_concept("stage1_project_purpose")
        assert s1 is not None
        assert s1.grounding_status == "sparse"

    def test_blueprint_fallback_without_profile_and_initial_topic_priority(self) -> None:
        generator = InterviewBlueprintGenerator()
        fb = generator.generate_fallback("owner/no-profile", initial_topic="Caching")
        assert fb.is_sparse_fallback is True
        assert fb.repo_id == "owner/no-profile"
        assert len(fb.unknown_areas) >= 1

        rich_bp = generator.generate_from_profile(
            _make_rich_profile(), initial_topic="vector_store"
        )
        vs_concept = next(
            c for c in rich_bp.concepts if "app/rag/vector_store.py" in c.relevant_modules
            and c.stage == InterviewStage.IMPLEMENTATION_INVESTIGATION
        )
        assert vs_concept.priority == 1


class TestConceptCoverageAndMemory:
    """Tests for substantive concept coverage tracking and ConversationMemoryController."""

    def test_mentioning_concept_does_not_mark_understood(self) -> None:
        bp = InterviewBlueprintGenerator().generate_from_profile(_make_rich_profile())
        tracker = ConceptCoverageTracker.from_blueprint(bp)

        # Introducing a concept sets INTRODUCED, never UNDERSTOOD
        rec = tracker.mark_introduced("stage1_project_purpose", angle="purpose_and_value")
        assert rec is not None
        assert rec.status == ConceptStatus.INTRODUCED
        assert rec.understanding_status == UnderstandingStatus.UNTESTED
        assert rec.exploration_count == 0

        # A trivial or shallow mention (short text / low score) must NOT mark UNDERSTOOD
        rec_after_shallow = tracker.record_exploration(
            concept_id="stage1_project_purpose",
            evaluation_data={"overall_score": 5.5, "correctness": True, "should_follow_up": True},
            candidate_answer="Yes it uses RAG.",
            angle="purpose_and_value",
        )
        assert rec_after_shallow.exploration_count == 1
        assert rec_after_shallow.status == ConceptStatus.REQUIRES_FOLLOW_UP
        assert rec_after_shallow.understanding_status == UnderstandingStatus.PARTIAL

        # Substantive grounded explanation promotes to UNDERSTOOD / CONFIDENT
        rec_after_solid = tracker.record_exploration(
            concept_id="stage1_project_purpose",
            evaluation_data={
                "overall_score": 8.6,
                "correctness": True,
                "should_follow_up": False,
                "grounded_in_evidence": True,
                "verifications": [{"claim_id": "c1", "verdict": "supported"}],
            },
            candidate_answer=(
                "RAG Coach validates engineering knowledge against the candidate's actual GitHub "
                "repository by indexing AST chunks and verifying claims."
            ),
            angle="gap_clarification",
        )
        assert rec_after_solid.exploration_count == 2
        assert rec_after_solid.status == ConceptStatus.UNDERSTOOD
        assert rec_after_solid.understanding_status == UnderstandingStatus.CONFIDENT

    def test_memory_records_claims_contradictions_and_roundtrips(self) -> None:
        bp = InterviewBlueprintGenerator().generate_from_profile(_make_rich_profile())
        memory = ConversationMemoryController.initialize(bp)

        memory.record_question_planned(
            stage=InterviewStage.SYSTEM_ARCHITECTURE,
            concept_id="stage2_system_architecture",
            topic="System Architecture",
            objective="Explain persistence and vector storage.",
            angle="architecture_overview",
            target_modules=["app/rag/vector_store.py"],
            turn_index=0,
        )

        memory.record_turn_outcome(
            turn_index=0,
            question="How does the system persist checkpoints and vectors?",
            candidate_answer="It stores checkpoints in Redis and vectors in Pinecone.",
            evaluation_data={
                "overall_score": 3.0,
                "correctness": False,
                "should_follow_up": True,
                "weaknesses": ["Contradicts SQLite and ChromaDB implementation."],
                "claims": [
                    {
                        "claim_id": "c1",
                        "statement": "Checkpoints are stored in Redis.",
                        "category": "architecture",
                    },
                    {
                        "claim_id": "c2",
                        "statement": "Uses proprietary caching layer for auth.",
                        "category": "dependency",
                    },
                ],
                "verifications": [
                    {
                        "claim_id": "c1",
                        "verdict": "contradicted",
                        "contradiction_detail": "Code uses SQLite checkpointer, not Redis.",
                        "citations": [{"file_path": "app/orchestrator/graph.py"}],
                    },
                    {
                        "claim_id": "c2",
                        "verdict": "unverified_insufficient_evidence",
                        "reasoning": "No caching layer evidence found.",
                    },
                ],
                "discrepancies": [
                    {
                        "discrepancy_id": "d1",
                        "claim_id": "c1",
                        "claimed_assertion": "Checkpoints are stored in Redis.",
                        "actual_codebase_behavior": "Uses SQLite checkpointer.",
                        "explanation": "Code uses SQLite checkpointer, not Redis.",
                        "evidence_citations": [{"file_path": "app/orchestrator/graph.py"}],
                    }
                ],
            },
            stage=InterviewStage.SYSTEM_ARCHITECTURE,
            concept_id="stage2_system_architecture",
            topic="System Architecture",
            objective="Explain persistence and vector storage.",
            angle="architecture_overview",
            context_chunks=[{"file_path": "app/orchestrator/graph.py", "symbol_name": "node_eval"}],
            blueprint=bp,
        )

        assert len(memory.state.turns) == 1
        assert len(memory.state.contradictions) == 1
        assert len(memory.state.unsupported_claims) == 1
        assert "stage2_system_architecture" in memory.state.misunderstood_concepts
        assert len(memory.get_open_follow_ups()) >= 1
        assert "app/orchestrator/graph.py" in memory.state.investigated_modules

        # Serialization / checkpoint roundtrip
        serialized = memory.to_dict()
        restored = ConversationMemoryController.from_dict(serialized)
        assert restored.state.asked_questions == memory.state.asked_questions
        assert len(restored.state.contradictions) == 1
        assert restored.coverage.get_record("stage2_system_architecture") is not None
        assert (
            restored.coverage.get_record("stage2_system_architecture").status  # type: ignore[union-attr]
            == ConceptStatus.REQUIRES_FOLLOW_UP
        )


class TestDiversityController:
    """Tests for multi-angle revisit allowance and duplicate objective prevention."""

    def test_blocks_duplicate_objective_allows_distinct_angle_on_same_module(self) -> None:
        bp = InterviewBlueprintGenerator().generate_from_profile(_make_rich_profile())
        memory = ConversationMemoryController.initialize(bp)
        diversity = DiversityController()

        impl_concept = bp.get_concept("stage4_impl_app_api_auth_py")
        assert impl_concept is not None

        # Turn 1: Explore design rationale
        obj_1 = "Investigate app/api/auth.py from Design Rationale perspective."
        memory.record_question_planned(
            stage=InterviewStage.IMPLEMENTATION_INVESTIGATION,
            concept_id=impl_concept.concept_id,
            topic=impl_concept.name,
            objective=obj_1,
            angle=InvestigationAngle.DESIGN_RATIONALE.value,
            target_modules=impl_concept.relevant_modules,
            turn_index=0,
        )
        memory.record_turn_outcome(
            turn_index=0,
            question="Why was auth.py designed with middleware?",
            candidate_answer=(
                "AuthMiddleware intercepts routes and validates JWT tokens before handlers execute."
            ),
            evaluation_data={"overall_score": 7.0, "correctness": True, "should_follow_up": False},
            stage=InterviewStage.IMPLEMENTATION_INVESTIGATION,
            concept_id=impl_concept.concept_id,
            topic=impl_concept.name,
            objective=obj_1,
            angle=InvestigationAngle.DESIGN_RATIONALE.value,
            context_chunks=[{"file_path": "app/api/auth.py"}],
            blueprint=bp,
        )

        # Near-identical objective + same angle must be rejected
        dup_assessment = diversity.assess_candidate(
            concept=impl_concept,
            objective="Investigate app/api/auth.py from Design Rationale perspective.",
            angle=InvestigationAngle.DESIGN_RATIONALE,
            memory=memory,
            has_uncovered_alternatives=True,
        )
        assert dup_assessment.allowed is False
        assert dup_assessment.repetition_risk >= 0.75

        # Same module/concept from a DIFFERENT angle (error handling) must be ALLOWED
        fresh_assessment = diversity.assess_candidate(
            concept=impl_concept,
            objective="Examine expired or malformed JWT error handling in app/api/auth.py.",
            angle=InvestigationAngle.ERROR_HANDLING,
            memory=memory,
            has_uncovered_alternatives=True,
        )
        assert fresh_assessment.allowed is True
        assert fresh_assessment.justified_revisit is True

    def test_avoids_understood_concept_when_uncovered_exist(self) -> None:
        bp = InterviewBlueprintGenerator().generate_from_profile(_make_rich_profile())
        memory = ConversationMemoryController.initialize(bp)
        diversity = DiversityController()

        c1 = bp.get_concept("stage1_project_purpose")
        assert c1 is not None
        memory.record_turn_outcome(
            turn_index=0,
            question="What problem does RAG Coach solve?",
            candidate_answer=(
                "It conducts technical mock interviews grounded directly in a developer's GitHub "
                "codebase using ChromaDB and LangGraph."
            ),
            evaluation_data={
                "overall_score": 9.0,
                "correctness": True,
                "should_follow_up": False,
                "grounded_in_evidence": True,
            },
            stage=InterviewStage.PROJECT_UNDERSTANDING,
            concept_id=c1.concept_id,
            topic=c1.name,
            objective="Investigate purpose",
            angle=InvestigationAngle.PURPOSE_AND_VALUE.value,
            blueprint=bp,
        )

        assessment = diversity.assess_candidate(
            concept=c1,
            objective="Re-check project purpose",
            angle=InvestigationAngle.PURPOSE_AND_VALUE,
            memory=memory,
            has_uncovered_alternatives=True,
        )
        assert assessment.allowed is False


class TestAdaptiveProgressionController:
    """Tests for Hybrid 5-stage progression, foundation gap protection, and wrap-up."""

    def test_progresses_through_stages_and_guards_misunderstood_foundation(self) -> None:
        bp = InterviewBlueprintGenerator().generate_from_profile(_make_rich_profile())
        memory = ConversationMemoryController.initialize(bp)
        planner = AdaptiveProgressionController()

        # Turn 0 -> Must start at Stage 1
        d0 = planner.plan_next_step(bp, memory, turn_index=0, max_turns=6)
        assert d0.stage == InterviewStage.PROJECT_UNDERSTANDING
        assert d0.concept_id == "stage1_project_purpose"

        # Candidate fails Stage 1 project purpose -> controller must NOT jump to Stage 4!
        memory.record_question_planned(
            stage=d0.stage,
            concept_id=d0.concept_id,
            topic=d0.topic,
            objective=d0.objective,
            angle=d0.angle.value,
            target_modules=d0.target_modules,
            turn_index=0,
        )
        memory.record_turn_outcome(
            turn_index=0,
            question="What is the purpose of this repo?",
            candidate_answer="Not sure, maybe a web scraper.",
            evaluation_data={
                "overall_score": 2.5,
                "correctness": False,
                "should_follow_up": True,
                "weaknesses": ["Misunderstood core project purpose."],
            },
            stage=d0.stage,
            concept_id=d0.concept_id,
            topic=d0.topic,
            objective=d0.objective,
            angle=d0.angle.value,
            blueprint=bp,
        )

        d_clarify = planner.plan_next_step(bp, memory, turn_index=1, max_turns=6)
        assert d_clarify.stage == InterviewStage.PROJECT_UNDERSTANDING
        assert d_clarify.concept_id == "stage1_project_purpose"
        assert d_clarify.action == "revisit_earlier_stage"

        # Now candidate explains Stage 1 clearly -> advances to Stage 2
        memory.record_turn_outcome(
            turn_index=1,
            question="Clarify project purpose?",
            candidate_answer=(
                "It runs repository-grounded mock technical interviews using RAG and LangGraph."
            ),
            evaluation_data={
                "overall_score": 8.5,
                "correctness": True,
                "should_follow_up": False,
                "grounded_in_evidence": True,
            },
            stage=d_clarify.stage,
            concept_id=d_clarify.concept_id,
            topic=d_clarify.topic,
            objective=d_clarify.objective,
            angle=d_clarify.angle.value,
            blueprint=bp,
        )

        d_stage2 = planner.plan_next_step(bp, memory, turn_index=2, max_turns=6)
        assert d_stage2.stage == InterviewStage.SYSTEM_ARCHITECTURE
        assert d_stage2.action == "transition_stage"

    def test_security_weakness_triggers_security_follow_up_angle(self) -> None:
        bp = InterviewBlueprintGenerator().generate_from_profile(_make_rich_profile())
        memory = ConversationMemoryController.initialize(bp)
        planner = AdaptiveProgressionController()

        # Satisfy Stage 1 & Stage 2 minimally so we probe auth
        s1 = bp.get_concept("stage1_project_purpose")
        assert s1 is not None
        memory.record_turn_outcome(
            turn_index=0,
            question="Purpose?",
            candidate_answer=(
                "Repository-grounded AI interviewer coaching developers on their code."
            ),
            evaluation_data={
                "overall_score": 8.5,
                "correctness": True,
                "grounded_in_evidence": True,
            },
            stage=InterviewStage.PROJECT_UNDERSTANDING,
            concept_id=s1.concept_id,
            topic=s1.name,
            objective="Verify purpose",
            angle=InvestigationAngle.PURPOSE_AND_VALUE.value,
            blueprint=bp,
        )

        # Record a turn with a security weakness
        memory.record_turn_outcome(
            turn_index=1,
            question="How are API routes protected?",
            candidate_answer="Routes trust user headers directly without verifying JWT signatures.",
            evaluation_data={
                "overall_score": 4.0,
                "correctness": False,
                "should_follow_up": True,
                "weaknesses": ["Security vulnerability: JWT signature verification skipped."],
            },
            stage=InterviewStage.IMPLEMENTATION_INVESTIGATION,
            concept_id="stage4_impl_app_api_auth_py",
            topic="Implementation: auth.py",
            objective="Inspect auth implementation",
            angle=InvestigationAngle.IMPLEMENTATION_MECHANICS.value,
            blueprint=bp,
        )

        fu_decision = planner.plan_next_step(
            bp, memory, turn_index=1, max_turns=5, follow_up_count=1, max_follow_ups=2
        )
        assert fu_decision.is_follow_up is True
        assert fu_decision.angle == InvestigationAngle.SECURITY_AND_BOUNDARIES
        assert fu_decision.concept_id == "stage4_impl_app_api_auth_py"

    def test_handles_exhausted_coverage_and_sparse_blueprint(self) -> None:
        bp = InterviewBlueprintGenerator().generate_fallback("owner/sparse")
        memory = ConversationMemoryController.initialize(bp)
        planner = AdaptiveProgressionController()

        # Mark every concept UNDERSTOOD
        for idx, concept in enumerate(bp.concepts):
            memory.record_turn_outcome(
                turn_index=idx,
                question=f"Q {idx}",
                candidate_answer=(
                    "Comprehensive grounded architectural answer covering all details."
                ),
                evaluation_data={
                    "overall_score": 9.0,
                    "correctness": True,
                    "should_follow_up": False,
                    "grounded_in_evidence": True,
                },
                stage=concept.stage,
                concept_id=concept.concept_id,
                topic=concept.name,
                objective=f"Obj {idx}",
                angle=InvestigationAngle.DESIGN_RATIONALE.value,
                blueprint=bp,
            )

        decision = planner.plan_next_step(bp, memory, turn_index=5, max_turns=8)
        assert decision.action == "exhausted_wrap_up"
        assert decision.stage == InterviewStage.ADAPTIVE_FOLLOW_UPS
        assert decision.angle != InvestigationAngle.DESIGN_RATIONALE

    def test_full_five_stage_hybrid_progression_in_five_turns(self) -> None:
        bp = InterviewBlueprintGenerator().generate_from_profile(_make_rich_profile())
        memory = ConversationMemoryController.initialize(bp)
        planner = AdaptiveProgressionController()

        observed_stages: list[InterviewStage] = []
        for turn_idx in range(5):
            decision = planner.plan_next_step(
                bp, memory, turn_index=turn_idx, max_turns=5, follow_up_count=0
            )
            observed_stages.append(decision.stage)
            memory.record_question_planned(
                stage=decision.stage,
                concept_id=decision.concept_id,
                topic=decision.topic,
                objective=decision.objective,
                angle=decision.angle.value,
                target_modules=decision.target_modules,
                turn_index=turn_idx,
            )
            # On Stage 3 (turn 2), leave a partial weakness so Stage 5 has an adaptive target
            eval_payload = (
                {
                    "overall_score": 6.0,
                    "correctness": True,
                    "should_follow_up": False,
                    "weaknesses": ["Trade-offs under high concurrency need deeper analysis."],
                }
                if turn_idx == 2
                else {
                    "overall_score": 8.8,
                    "correctness": True,
                    "should_follow_up": False,
                    "grounded_in_evidence": True,
                }
            )
            memory.record_turn_outcome(
                turn_index=turn_idx,
                question=f"Question {turn_idx}",
                candidate_answer=(
                    "Detailed architectural and implementation answer referencing repository code."
                ),
                evaluation_data=eval_payload,
                stage=decision.stage,
                concept_id=decision.concept_id,
                topic=decision.topic,
                objective=decision.objective,
                angle=decision.angle.value,
                blueprint=bp,
            )

        assert observed_stages[0] == InterviewStage.PROJECT_UNDERSTANDING
        assert observed_stages[1] == InterviewStage.SYSTEM_ARCHITECTURE
        assert InterviewStage.ENGINEERING_DECISIONS in observed_stages
        assert InterviewStage.IMPLEMENTATION_INVESTIGATION in observed_stages
        assert [s.order for s in observed_stages[:4]] == sorted(
            s.order for s in observed_stages[:4]
        )


class _TopicAlignedTestEngine(MockInterviewEngine):
    """Test engine whose generated questions align with the planned topic."""

    def generate_question(
        self,
        repo_id: str,
        topic: str,
        turn_index: int,
        context_chunks: list[ContextChunkRef],
        previous_questions: list[str],
        difficulty: str = "medium",
        is_follow_up: bool = False,
        previous_answer: str | None = None,
        previous_evaluation: object | None = None,
    ) -> GeneratedQuestion:
        return GeneratedQuestion(
            question_text=(
                f"Regarding '{topic}' in '{repo_id}', explain the purpose, design boundaries, "
                f"and key repository components involved (turn {turn_index + 1})."
            ),
            topic=topic,
            difficulty=difficulty,
            question_type="follow_up" if is_follow_up else "architecture",
            code_references=context_chunks,
            rubric=EvaluationRubric(
                criteria=[f"Clear explanation of {topic}"],
                key_points=[topic, "RAG Coach", "ChromaDB"],
                max_score=10.0,
            ),
            is_follow_up=is_follow_up,
            follow_up_for_turn=turn_index if is_follow_up else None,
        )


class TestLangGraphAndCheckpointPersistence:
    """End-to-end integration tests across LangGraph, SQLite checkpoints, and InterviewService."""

    def test_graph_persists_blueprint_and_memory_across_interrupt_and_resume(self) -> None:
        mock_retrieval = MagicMock(spec=RetrievalService)
        mock_retrieval.resolve_repo_id.return_value = "acme/rag-coach"
        mock_retrieval.search.return_value = SearchResponse(
            repo_id="acme/rag-coach",
            query="RAG Coach",
            total_results=1,
            results=[
                QueryResult(
                    chunk_id="c1",
                    repo_id="acme/rag-coach",
                    file_path="app/api/auth.py",
                    language="python",
                    chunk_type="function",
                    symbol_name="verify_jwt_token",
                    start_line=10,
                    end_line=30,
                    content="def verify_jwt_token(token: str): ...",
                    distance=0.1,
                    score=0.9,
                )
            ],
        )

        bp = InterviewBlueprintGenerator().generate_from_profile(_make_rich_profile())
        memory = ConversationMemoryController.initialize(bp)

        with sqlite_checkpointer_context(":memory:") as checkpointer:
            graph = build_interview_graph(
                retrieval_service=mock_retrieval,
                engine=_TopicAlignedTestEngine(),
                checkpointer=checkpointer,
            )
            config = make_thread_config("int_phase7c_graph_1")
            init_state = create_initial_interview_state(
                interview_id="int_phase7c_graph_1",
                repo_id="acme/rag-coach",
                max_turns=2,
                max_follow_ups=0,
                blueprint=bp.model_dump(mode="json"),
                memory=memory.to_dict(),
                interview_stage=memory.state.current_stage.value,
            )

            # Turn 0 interrupt
            graph.invoke(init_state, config=config)
            snap_1 = graph.get_state(config)
            assert snap_1.values["status"] == "waiting_for_answer"
            assert snap_1.values["interview_stage"] == InterviewStage.PROJECT_UNDERSTANDING.value
            assert snap_1.values["current_plan"]["concept_id"] == "stage1_project_purpose"

            # Answer Turn 0 -> advances to Turn 1 (Stage 2)
            graph.invoke(
                Command(
                    resume=(
                        "RAG Coach helps software engineers practice technical interviews "
                        "grounded in their own repository using verify_jwt_token and RAG."
                    )
                ),
                config=config,
            )
            snap_2 = graph.get_state(config)
            assert snap_2.values["status"] == "waiting_for_answer"
            assert snap_2.values["current_turn"] == 1
            assert snap_2.values["interview_stage"] == InterviewStage.SYSTEM_ARCHITECTURE.value
            restored_mem = ConversationMemoryController.from_dict(snap_2.values["memory"])
            assert len(restored_mem.state.turns) == 1
            assert "stage1_project_purpose" in restored_mem.state.explored_concepts

            # Answer Turn 1 -> completes interview and produces report
            final_res = graph.invoke(
                Command(
                    resume=(
                        "The architecture connects FastAPI routes, LangGraph orchestrator, "
                        "and ChromaDB retrieval cleanly."
                    )
                ),
                config=config,
            )
            assert final_res["status"] == "completed"
            assert final_res["summary_report"] is not None
            assert len(final_res["turns"]) == 2
            final_mem = ConversationMemoryController.from_dict(final_res["memory"])
            assert len(final_mem.state.turns) == 2

    def test_service_uses_cached_profile_and_survives_restart_via_api(
        self, tmp_path: Path
    ) -> None:
        cache_dir = tmp_path / "profile_cache"
        cache = ProfileCache(cache_dir=cache_dir)
        profile = _make_rich_profile("sample/repo")
        cache.set(profile)

        # Verify ProfileCache.get_latest works by repo_id alone
        latest = cache.get_latest("sample/repo")
        assert latest is not None
        assert latest.content_hash == profile.content_hash

        test_chroma = ChromaVectorStore(
            persist_directory=str(tmp_path / "chroma"),
            collection_name="phase7c_test",
        )
        test_embedder = MockEmbeddingProvider()
        doc = "def verify_jwt_token(token: str): return True"
        test_chroma.upsert(
            [
                VectorRecord(
                    id="sample/repo:app/api/auth.py:func:verify_jwt_token:1:h1",
                    embedding=test_embedder.embed_text(doc),
                    document=doc,
                    metadata={
                        "repo_id": "sample/repo",
                        "file_path": "app/api/auth.py",
                        "language": "python",
                        "chunk_type": "function",
                        "symbol_name": "verify_jwt_token",
                        "start_line": 1,
                        "end_line": 3,
                        "repo_content_hash": profile.content_hash,
                    },
                )
            ]
        )

        db_file = tmp_path / "phase7c_checkpoints.sqlite"

        # Session 1: Create interview via API with cached profile
        mgr_1 = SQLiteCheckpointerManager(db_path=db_file)
        app.dependency_overrides[get_vector_store] = lambda: test_chroma
        app.dependency_overrides[get_embedding_provider] = lambda: test_embedder
        app.dependency_overrides[get_checkpointer_manager] = lambda: mgr_1
        app.dependency_overrides[get_interview_engine] = _TopicAlignedTestEngine
        app.dependency_overrides[get_profile_cache] = lambda: cache

        with TestClient(app) as client_1:
            res = client_1.post(
                "/api/interviews",
                json={"repo_id": "sample/repo", "max_turns": 2, "max_follow_ups": 0},
            )
            assert res.status_code == 201
            payload = res.json()
            interview_id = payload["interview_id"]
            assert payload["current_topic"] == "Project Purpose & Problem Statement"

        mgr_1.close()
        app.dependency_overrides.clear()

        # Session 2: Restart manager & verify blueprint/memory survive checkpoint recovery
        mgr_2 = SQLiteCheckpointerManager(db_path=db_file)
        retrieval = RetrievalService(
            vector_store=test_chroma,
            embedding_provider=test_embedder,
        )
        service_2 = InterviewService(
            retrieval_service=retrieval,
            vector_store=test_chroma,
            checkpointer_manager=mgr_2,
            engine=_TopicAlignedTestEngine(),
            profile_cache=cache,
        )

        snap_before = service_2._graph.get_state(make_thread_config(interview_id))
        assert snap_before.values["blueprint"]["project_name"] == "RAG Coach"
        assert snap_before.values["memory"]["current_stage"] == (
            InterviewStage.PROJECT_UNDERSTANDING.value
        )

        # Submit answer after restart -> memory updates and persists
        after_resp = service_2.submit_answer(
            interview_id,
            (
                "RAG Coach builds project-grounded mock interviews "
                "using verify_jwt_token and ChromaDB."
            ),
        )
        assert after_resp.current_turn == 1
        snap_after = service_2._graph.get_state(make_thread_config(interview_id))
        mem_after = ConversationMemoryController.from_dict(snap_after.values["memory"])
        assert len(mem_after.state.turns) == 1
        assert snap_after.values["interview_stage"] == InterviewStage.SYSTEM_ARCHITECTURE.value

        mgr_2.close()



class TestProfileVersionIntegrity:
    """Audit Area 1: Profile version verification and stale-profile rejection."""

    def test_stale_profile_after_reindex_falls_back_safely_while_existing_session_retains_bp(
        self, tmp_path: Path
    ) -> None:
        cache = ProfileCache(cache_dir=tmp_path / "cache")
        old_profile = _make_rich_profile("acme/versioned")
        cache.set(old_profile)

        chroma = ChromaVectorStore(
            persist_directory=str(tmp_path / "chroma"),
            collection_name="version_integrity",
        )
        embedder = MockEmbeddingProvider()
        indexing = IndexingService(vector_store=chroma, embedding_provider=embedder)

        # Initial index matching old_profile.content_hash
        chunk_v1 = CodeChunk(
            repo_owner="acme",
            repo_name="versioned",
            repo_url="https://github.com/acme/versioned",
            file_path="app/api/auth.py",
            language="python",
            content="def verify_jwt_token(token: str): return True",
            chunk_index=0,
            start_line=1,
            end_line=2,
            symbol_name="verify_jwt_token",
            chunk_type="function",
        )
        indexing.index_chunks(
            repo_id="acme/versioned",
            chunks=[chunk_v1],
            content_hash=old_profile.content_hash,
            commit_sha="commit_v1",
        )

        db_file = tmp_path / "checkpoints.sqlite"
        mgr = SQLiteCheckpointerManager(db_path=db_file)
        service = InterviewService(
            retrieval_service=RetrievalService(chroma, embedder),
            vector_store=chroma,
            checkpointer_manager=mgr,
            engine=_TopicAlignedTestEngine(),
            profile_cache=cache,
        )

        # Interview created at v1 must use old_profile
        from backend.app.interview.models import CreateInterviewRequest

        resp_v1 = service.create_interview(
            CreateInterviewRequest(repo_id="acme/versioned", max_turns=2, max_follow_ups=0)
        )
        snap_v1 = service._graph.get_state(make_thread_config(resp_v1.interview_id))
        assert snap_v1.values["blueprint"]["is_sparse_fallback"] is False
        assert snap_v1.values["blueprint"]["content_hash"] == old_profile.content_hash

        # Reindex repo at v2 with a different content_hash / commit_sha
        chunk_v2 = chunk_v1.model_copy(
            update={"content": "def verify_jwt_token(token: str): return False"}
        )
        indexing.index_chunks(
            repo_id="acme/versioned",
            chunks=[chunk_v2],
            force_reindex=True,
            content_hash="new_hash_v2_9999999999",
            commit_sha="commit_v2",
        )

        # New interview must NOT silently use stale old_profile; must fall back cleanly
        resp_v2 = service.create_interview(
            CreateInterviewRequest(repo_id="acme/versioned", max_turns=2, max_follow_ups=0)
        )
        snap_v2 = service._graph.get_state(make_thread_config(resp_v2.interview_id))
        assert snap_v2.values["blueprint"]["is_sparse_fallback"] is True

        # Existing v1 interview must retain its original blueprint across resume
        resumed_v1 = service.resume_interview(resp_v1.interview_id)
        assert resumed_v1.interview_id == resp_v1.interview_id
        snap_v1_after = service._graph.get_state(make_thread_config(resp_v1.interview_id))
        assert snap_v1_after.values["blueprint"]["content_hash"] == old_profile.content_hash
        assert snap_v1_after.values["blueprint"]["is_sparse_fallback"] is False

        mgr.close()

    def test_repo_id_alone_cannot_match_cached_profile_without_version_metadata(
        self, tmp_path: Path
    ) -> None:
        cache = ProfileCache(cache_dir=tmp_path / "cache")
        profile = _make_rich_profile("acme/unverified")
        cache.set(profile)

        # Without expected_content_hash / index_fingerprint / commit_sha -> refused
        assert cache.get_verified("acme/unverified") is None

        # Even with an index_fingerprint, if no binding exists for it -> refused
        assert (
            cache.get_verified(
                "acme/unverified",
                expected_index_fingerprint="unmatched_fp_123",
            )
            is None
        )

        # Once explicitly bound to that index_fingerprint, verification succeeds
        cache.bind_version(
            "acme/unverified",
            profile.content_hash,
            index_fingerprint="matched_fp_456",
            commit_sha="sha_456",
        )
        verified = cache.get_verified(
            "acme/unverified",
            expected_index_fingerprint="matched_fp_456",
        )
        assert verified is not None
        assert verified.content_hash == profile.content_hash

        # Conflicting commit SHA still rejects
        assert (
            cache.get_verified(
                "acme/unverified",
                expected_index_fingerprint="matched_fp_456",
                expected_commit_sha="different_sha_999",
            )
            is None
        )


class TestCandidateUnderstandingHardening:
    """Audit Area 2: Grounding vs conceptual scores, insufficient evidence, concise answers."""

    def test_high_score_without_grounding_cannot_mark_understood(self) -> None:
        bp = InterviewBlueprintGenerator().generate_from_profile(_make_rich_profile())
        tracker = ConceptCoverageTracker.from_blueprint(bp)

        # overall_score=8.8 but grounded_in_evidence=False and low codebase_grounding
        rec = tracker.record_exploration(
            concept_id="stage2_system_architecture",
            evaluation_data={
                "overall_score": 8.8,
                "technical_accuracy": 9.0,
                "codebase_grounding": 3.0,
                "correctness": True,
                "should_follow_up": False,
                "grounded_in_evidence": False,
                "verifications": [
                    {
                        "claim_id": "c1",
                        "verdict": "general_knowledge",
                        "reasoning": "Valid general layered architecture principle.",
                    }
                ],
            },
            candidate_answer=(
                "Layered systems separate API routing, business orchestration, and storage "
                "because decoupling improves maintainability."
            ),
        )

        assert rec.status != ConceptStatus.UNDERSTOOD
        assert rec.understanding_status == UnderstandingStatus.CONCEPTUAL_ONLY
        assert rec.conceptual_understanding is True
        assert rec.repo_grounded is False
        assert len(rec.reported_motivations) >= 1

    def test_insufficient_evidence_does_not_classify_candidate_as_misunderstood(self) -> None:
        bp = InterviewBlueprintGenerator().generate_from_profile(_make_rich_profile())
        tracker = ConceptCoverageTracker.from_blueprint(bp)
        dec_concept = next(
            c
            for c in bp.concepts
            if c.stage == InterviewStage.ENGINEERING_DECISIONS and "chromadb" in c.name.lower()
        )

        rec = tracker.record_exploration(
            concept_id=dec_concept.concept_id,
            evaluation_data={
                "overall_score": 7.0,
                "correctness": True,
                "should_follow_up": False,
                "grounded_in_evidence": False,
                "verifications": [
                    {
                        "claim_id": "c1",
                        "verdict": "unverified_insufficient_evidence",
                        "reasoning": "No telemetry module indexed to confirm claim.",
                    }
                ],
            },
            candidate_answer=(
                "We embedded ChromaDB to avoid managing a separate cluster and emit metrics."
            ),
        )

        assert rec.understanding_status != UnderstandingStatus.MISUNDERSTOOD
        assert rec.grounding_assessment == "unverified_insufficient_evidence"
        assert rec.unsupported_claims_count == 1

    def test_concise_technically_accurate_answer_accepted_over_25_char_limit(self) -> None:
        assert is_substantive_answer("Uses SqliteSaver WAL") is True
        assert is_substantive_answer("JWT via verify_jwt_token") is True
        assert is_substantive_answer("idk") is False
        assert is_substantive_answer("I don't know") is False
        assert is_substantive_answer("yes") is False

        bp = InterviewBlueprintGenerator().generate_from_profile(_make_rich_profile())
        tracker = ConceptCoverageTracker.from_blueprint(bp)
        rec = tracker.record_exploration(
            concept_id="stage4_impl_app_api_auth_py",
            evaluation_data={
                "overall_score": 8.2,
                "codebase_grounding": 8.5,
                "correctness": True,
                "should_follow_up": False,
                "grounded_in_evidence": True,
                "verifications": [{"claim_id": "c1", "verdict": "supported"}],
            },
            candidate_answer="Uses verify_jwt_token",  # 21 chars (< 25) but technically grounded
        )
        assert rec.status == ConceptStatus.UNDERSTOOD
        assert rec.understanding_status == UnderstandingStatus.CONFIDENT
        assert rec.repo_grounded is True


class TestMemoryConsistencyAndIsolation:
    """Audit Area 3: Idempotency, multi-interview isolation, cancellation, pre-7C compat."""

    def test_idempotent_turn_recording_and_compact_evidence_storage(self) -> None:
        bp = InterviewBlueprintGenerator().generate_from_profile(_make_rich_profile())
        memory = ConversationMemoryController.initialize(bp)

        large_snippet = "def very_large_function():\n" + ("    x = 1\n" * 100)
        kwargs = dict(
            turn_index=0,
            question="What is the purpose of RAG Coach?",
            candidate_answer="It runs technical interviews grounded in user codebases.",
            evaluation_data={
                "overall_score": 8.5,
                "correctness": True,
                "grounded_in_evidence": True,
                "claims": [{"claim_id": "c1", "statement": "Grounded in codebases."}],
                "verifications": [{"claim_id": "c1", "verdict": "supported"}],
            },
            stage=InterviewStage.PROJECT_UNDERSTANDING,
            concept_id="stage1_project_purpose",
            topic="Project Purpose & Problem Statement",
            objective="Verify purpose",
            angle="purpose_and_value",
            context_chunks=[
                {
                    "file_path": "app/api/auth.py",
                    "symbol_name": "verify_jwt_token",
                    "content": large_snippet,
                }
            ],
            blueprint=bp,
        )

        memory.record_turn_outcome(**kwargs)  # type: ignore[arg-type]
        memory.record_turn_outcome(**kwargs)  # type: ignore[arg-type]

        assert len(memory.state.turns) == 1
        assert len(memory.state.claims) == 1
        rec = memory.coverage.get_record("stage1_project_purpose")
        assert rec is not None and rec.exploration_count == 1
        # Raw large snippet content must NOT be duplicated into memory.to_dict()
        assert "very_large_function" not in str(memory.to_dict())

    def test_two_independent_interviews_cancel_resume_and_pre7c_compat(
        self, tmp_path: Path
    ) -> None:
        chroma = ChromaVectorStore(
            persist_directory=str(tmp_path / "chroma"),
            collection_name="iso_test",
        )
        embedder = MockEmbeddingProvider()
        doc = "def verify_jwt_token(token: str): return True"
        chroma.upsert(
            [
                VectorRecord(
                    id="acme/shared:app/api/auth.py:func:verify_jwt_token:1:h1",
                    embedding=embedder.embed_text(doc),
                    document=doc,
                    metadata={"repo_id": "acme/shared", "file_path": "app/api/auth.py"},
                )
            ]
        )

        mgr = SQLiteCheckpointerManager(db_path=tmp_path / "shared_repo.sqlite")
        service = InterviewService(
            retrieval_service=RetrievalService(chroma, embedder),
            vector_store=chroma,
            checkpointer_manager=mgr,
            engine=_TopicAlignedTestEngine(),
        )
        from backend.app.interview.models import CreateInterviewRequest

        int_a = service.create_interview(
            CreateInterviewRequest(repo_id="acme/shared", max_turns=3, max_follow_ups=0)
        )
        int_b = service.create_interview(
            CreateInterviewRequest(repo_id="acme/shared", max_turns=3, max_follow_ups=0)
        )

        # Advance A, cancel B
        service.submit_answer(int_a.interview_id, "Interview A detailed repository explanation.")
        cancelled_b = service.cancel_interview(int_b.interview_id)
        assert cancelled_b.status == "cancelled"

        snap_a = service._graph.get_state(make_thread_config(int_a.interview_id))
        snap_b = service._graph.get_state(make_thread_config(int_b.interview_id))
        assert len(snap_a.values["memory"]["turns"]) == 1
        assert len(snap_b.values["memory"]["turns"]) == 0

        # Pre-7C state (no blueprint/memory keys) still runs cleanly without crashing
        pre7c_state = create_initial_interview_state("legacy_int", "acme/shared", max_turns=1)
        pre7c_state.pop("blueprint", None)
        pre7c_state.pop("memory", None)
        legacy_cfg = make_thread_config("legacy_int")
        service._graph.invoke(pre7c_state, config=legacy_cfg)
        legacy_snap = service._graph.get_state(legacy_cfg)
        assert legacy_snap.values["status"] == "waiting_for_answer"

        mgr.close()


class TestDiversitySemanticAndAlignment:
    """Audit Areas 4, 5 & 6: Semantic similarity, question divergence, edge cases."""

    def test_semantically_equivalent_objectives_detected_and_blocked(self) -> None:
        sim = compute_objective_similarity(
            "Explain the rationale behind selecting ChromaDB.",
            "Justify the choice of vector storage technology.",
            angle_a=InvestigationAngle.DESIGN_RATIONALE,
            angle_b=InvestigationAngle.DESIGN_RATIONALE,
        )
        assert sim >= DiversityController.OBJECTIVE_SIMILARITY_THRESHOLD

        bp = InterviewBlueprintGenerator().generate_from_profile(_make_rich_profile())
        memory = ConversationMemoryController.initialize(bp)
        diversity = DiversityController()
        concept = next(
            (
                c
                for c in bp.concepts
                if c.stage == InterviewStage.ENGINEERING_DECISIONS
                and "chromadb" in c.name.lower()
            ),
            None,
        )
        assert concept is not None

        memory.record_turn_outcome(
            turn_index=0,
            question="Why did you select ChromaDB?",
            candidate_answer="Embedded local persistence avoids external vector clusters.",
            evaluation_data={"overall_score": 7.5, "correctness": True},
            stage=concept.stage,
            concept_id=concept.concept_id,
            topic=concept.name,
            objective="Explain the rationale behind selecting ChromaDB.",
            angle=InvestigationAngle.DESIGN_RATIONALE.value,
            blueprint=bp,
        )

        assessment = diversity.assess_candidate(
            concept=concept,
            objective="Justify the choice of vector storage technology.",
            angle=InvestigationAngle.DESIGN_RATIONALE,
            memory=memory,
            has_uncovered_alternatives=True,
        )
        assert assessment.allowed is False
        assert assessment.repetition_risk >= 0.75

    def test_diverged_actual_question_does_not_falsely_credit_planned_concept(self) -> None:
        bp = InterviewBlueprintGenerator().generate_from_profile(_make_rich_profile())
        actual_cid, alignment = resolve_question_concept_alignment(
            blueprint=bp,
            planned_concept_id="stage1_project_purpose",
            question_text=(
                "In `app/rag/vector_store.py`, examine `ChromaVectorStore`. "
                "Explain its core responsibility."
            ),
            topic="Project Purpose & Problem Statement",
        )
        assert alignment == "diverged"
        assert actual_cid == "stage4_impl_app_rag_vector_store_py"

        # Verify through full LangGraph turn using MockInterviewEngine (which probes chunk file)
        mock_retrieval = MagicMock(spec=RetrievalService)
        mock_retrieval.resolve_repo_id.return_value = "acme/rag-coach"
        mock_retrieval.search.return_value = SearchResponse(
            repo_id="acme/rag-coach",
            query="purpose",
            total_results=1,
            results=[
                QueryResult(
                    chunk_id="c_vs",
                    repo_id="acme/rag-coach",
                    file_path="app/rag/vector_store.py",
                    language="python",
                    chunk_type="class",
                    symbol_name="ChromaVectorStore",
                    start_line=1,
                    end_line=20,
                    content="class ChromaVectorStore: pass",
                    distance=0.1,
                    score=0.9,
                )
            ],
        )

        memory = ConversationMemoryController.initialize(bp)
        with sqlite_checkpointer_context(":memory:") as cp:
            graph = build_interview_graph(
                retrieval_service=mock_retrieval,
                engine=MockInterviewEngine(),
                checkpointer=cp,
            )
            cfg = make_thread_config("div_check_1")
            init = create_initial_interview_state(
                "div_check_1",
                "acme/rag-coach",
                max_turns=2,
                max_follow_ups=0,
                blueprint=bp.model_dump(mode="json"),
                memory=memory.to_dict(),
                interview_stage=memory.state.current_stage.value,
            )
            graph.invoke(init, config=cfg)
            graph.invoke(
                Command(
                    resume=(
                        "ChromaVectorStore manages persistent ChromaDB collections "
                        "because local storage simplifies setup."
                    )
                ),
                config=cfg,
            )
            snap = graph.get_state(cfg)
            restored_mem = ConversationMemoryController.from_dict(snap.values["memory"])
            assert restored_mem.state.turns[0].planned_concept_id == "stage1_project_purpose"
            assert (
                restored_mem.state.turns[0].actual_concept_id
                == "stage4_impl_app_rag_vector_store_py"
            )
            assert restored_mem.state.turns[0].question_alignment == "diverged"
            s1_rec = restored_mem.coverage.get_record("stage1_project_purpose")
            assert s1_rec is not None
            assert s1_rec.status != ConceptStatus.UNDERSTOOD

    def test_repeated_idk_defers_concept_and_wrap_up_never_repeats_objectives(self) -> None:
        bp = InterviewBlueprintGenerator().generate_from_profile(_make_rich_profile())
        memory = ConversationMemoryController.initialize(bp)
        planner = AdaptiveProgressionController()

        # Candidate answers "I don't know" 3 times on stage1_project_purpose
        for turn_i in range(3):
            memory.record_turn_outcome(
                turn_index=turn_i,
                question="What does this project do?",
                candidate_answer="I don't know",
                evaluation_data={
                    "overall_score": 1.0,
                    "correctness": False,
                    "should_follow_up": True,
                    "weaknesses": ["Candidate could not explain project purpose."],
                },
                stage=InterviewStage.PROJECT_UNDERSTANDING,
                concept_id="stage1_project_purpose",
                topic="Project Purpose & Problem Statement",
                objective="Verify project purpose",
                angle=InvestigationAngle.PURPOSE_AND_VALUE.value,
                blueprint=bp,
            )

        # Follow-up queue must not stack 3 duplicate entries for same concept
        open_s1_opps = [
            o for o in memory.get_open_follow_ups() if o.concept_id == "stage1_project_purpose"
        ]
        assert len(open_s1_opps) == 1

        # Planner must auto-defer after max attempts and move forward instead of looping
        next_dec = planner.plan_next_step(
            bp, memory, turn_index=3, max_turns=6, follow_up_count=1, max_follow_ups=2
        )
        assert next_dec.concept_id != "stage1_project_purpose"
        assert "stage1_project_purpose" in memory.state.deferred_concepts

        # Exhausted wrap-up turns must rotate lenses/concepts so objectives never repeat
        seen_objectives: set[str] = set()
        fb_bp = InterviewBlueprintGenerator().generate_fallback("owner/exhaust")
        fb_mem = ConversationMemoryController.initialize(fb_bp)
        for idx, c in enumerate(fb_bp.concepts):
            fb_mem.record_turn_outcome(
                turn_index=idx,
                question=f"Q{idx}",
                candidate_answer="Thorough grounded explanation of repository module.",
                evaluation_data={
                    "overall_score": 9.0,
                    "correctness": True,
                    "grounded_in_evidence": True,
                },
                stage=c.stage,
                concept_id=c.concept_id,
                topic=c.name,
                objective=f"Obj {idx}",
                angle=InvestigationAngle.DESIGN_RATIONALE.value,
                blueprint=fb_bp,
            )

        for extra_turn in range(5, 9):
            d_wrap = planner.plan_next_step(fb_bp, fb_mem, turn_index=extra_turn, max_turns=10)
            assert d_wrap.objective not in seen_objectives
            seen_objectives.add(d_wrap.objective)
            fb_mem.record_turn_outcome(
                turn_index=extra_turn,
                question=f"Wrap Q{extra_turn}",
                candidate_answer="Solid synthesis connecting modules and trade-offs.",
                evaluation_data={
                    "overall_score": 8.5,
                    "correctness": True,
                    "grounded_in_evidence": True,
                },
                stage=d_wrap.stage,
                concept_id=d_wrap.concept_id,
                topic=d_wrap.topic,
                objective=d_wrap.objective,
                angle=d_wrap.angle.value,
                blueprint=fb_bp,
            )
