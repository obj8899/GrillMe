"""Phase 8C Behavioural Stress Testing, Contradiction Memory, and Evaluation Generalization Suite.

Exercises the complete offline production path (InterviewService + LangGraph +
SQLiteCheckpointerManager + ChromaVectorStore + MockEmbeddingProvider +
GeminiInterviewEngine + EvaluationPipeline + FactCheckingEvaluator +
AdaptiveProgressionController + ConversationMemoryController) across:
1. Four candidate personas (Strong, Average, Bluffing, Beginner) on 8 primary turns
2. Second unseen repository fixture (nova/task-pulse)
3. Non-consecutive cross-turn contradictions, reconciliation, and resolution
4. Unsupported scale/infra claims and proximity-negation boundaries
5. Follow-up anchor validation, anti-repetition fallback, and diversity control
6. Held-out Phase 8B generalization variants ("One more advantage", incomplete recall,
   spurious docstring/emailer citation resistance, keyword stuffing, off-target hedging)
7. Mid-session reindexing version pinning inside evaluation
8. SQLite checkpoint stress (follow-up pause/restart, cancel, concurrency)
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

import backend.app.interview  # noqa: F401
from backend.app.evaluation.evaluator import FactCheckingEvaluator
from backend.app.evaluation.models import ClaimVerdict, EvidenceBasis
from backend.app.evaluation.pipeline import EvaluationPipeline
from backend.app.ingestion.models import CodeChunk
from backend.app.intelligence.blueprint import InterviewBlueprintGenerator, InterviewStage
from backend.app.intelligence.cache import ProfileCache
from backend.app.intelligence.diversity import (
    InvestigationAngle,
    compute_objective_similarity,
)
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
    build_aligned_fallback_question,
    build_generation_context,
    validate_generated_question,
)
from backend.app.intelligence.question_models import GeneratedQuestionPayload
from backend.app.interview.checkpointer import SQLiteCheckpointerManager, make_thread_config
from backend.app.interview.engine.gemini import GeminiInterviewEngine
from backend.app.interview.engine.models import ContextChunkRef, EvaluationRubric
from backend.app.interview.exceptions import InterviewStateError
from backend.app.interview.models import CreateInterviewRequest
from backend.app.interview.services.interview_service import InterviewService
from backend.app.interview.state import create_initial_interview_state
from backend.app.llm.base import BaseLLMProvider
from backend.app.llm.models import LLMRequest, LLMResponse, TokenUsage
from backend.app.rag.embeddings.mock import MockEmbeddingProvider
from backend.app.rag.services.indexing_service import IndexingService
from backend.app.rag.services.retrieval_service import RetrievalService
from backend.app.rag.vector_store.chroma_store import ChromaVectorStore
from backend.app.reporting.synthesizer import DeterministicReportSynthesizer

T = TypeVar("T", bound=BaseModel)


def _chunk(
    repo_id: str,
    file_path: str,
    language: str,
    symbol_name: str,
    content: str,
    chunk_index: int,
    start_line: int = 1,
    end_line: int = 30,
) -> CodeChunk:
    owner, name = repo_id.split("/", 1)
    return CodeChunk(
        repo_owner=owner,
        repo_name=name,
        repo_url=f"https://github.com/{repo_id}",
        file_path=file_path,
        language=language,
        chunk_type="function",
        symbol_name=symbol_name,
        start_line=start_line,
        end_line=end_line,
        content=content,
        chunk_index=chunk_index,
    )


def _rag_coach_fixture() -> tuple[str, RepositoryKnowledgeProfile, list[CodeChunk]]:
    repo_id = "acme/rag-coach"
    profile = RepositoryKnowledgeProfile(
        repo_id=repo_id,
        project_name="RAG Coach",
        purpose=(
            "Conducts evidence-grounded mock technical interviews over a developer's own "
            "public GitHub repositories using semantic retrieval and adaptive questioning."
        ),
        problem_statement=(
            "Generic interview tools cannot verify candidate claims against repository code."
        ),
        core_functionality=[
            "GitHub repository parsing without executing repo code",
            "ChromaDB semantic code indexing with local embeddings",
            "LangGraph interview orchestration with SQLite WAL checkpointing",
        ],
        target_audience="Software engineers preparing for project interviews",
        tech_stack=["Python", "FastAPI", "LangGraph", "ChromaDB", "SQLite"],
        system_architecture=(
            "FastAPI routes drive a LangGraph state machine persisted in SQLite WAL; "
            "ChromaDB serves code evidence for evaluation."
        ),
        key_modules=[
            ModuleSummary(
                file_path="app/api/routes.py",
                purpose="FastAPI endpoints for interviews and answer submission",
                key_symbols=["create_interview", "submit_answer"],
                dependencies=["fastapi"],
            ),
            ModuleSummary(
                file_path="app/orchestrator/graph.py",
                purpose="LangGraph interview workflow and SQLite WAL checkpointer",
                key_symbols=["get_checkpointer", "route_progression"],
                dependencies=["langgraph", "sqlite3"],
            ),
            ModuleSummary(
                file_path="app/rag/retriever.py",
                purpose="ChromaDB semantic search and file retrieval",
                key_symbols=["RetrievalService", "search"],
                dependencies=["chromadb"],
            ),
            ModuleSummary(
                file_path="app/notifications/emailer.py",
                purpose="Optional summary email dispatch after interview completion",
                key_symbols=["send_summary_email"],
                dependencies=["smtplib"],
            ),
        ],
        data_flows=[
            DataFlowSummary(
                flow_name="Interview Turn Flow",
                description="submit_answer resumes LangGraph, queries ChromaDB, and scores claims.",
                entry_point="POST /api/interviews/{interview_id}/answer",
                stages=["app/api/routes.py", "app/orchestrator/graph.py", "app/rag/retriever.py"],
            )
        ],
        engineering_decisions=[
            DecisionSummary(
                decision="Use embedded ChromaDB and SQLite WAL checkpoints",
                rationale="Eliminates external DB services for local sessions.",
                trade_offs=["Single-node SQLite write lock concurrency ceiling."],
            )
        ],
        known_limitations=["Single-node SQLite write lock concurrency ceiling."],
        evidence_references=[
            "app/api/routes.py:submit_answer",
            "app/orchestrator/graph.py:get_checkpointer",
            "app/rag/retriever.py:RetrievalService",
        ],
        generated_at="2026-12-15T10:00:00Z",
        content_hash="phase8c_rag_hash",
        confidence_score=0.95,
        verified_facts=[
            "app/orchestrator/graph.py configures SQLite WAL via PRAGMA journal_mode=WAL",
            "app/rag/retriever.py validates repo_id and queries ChromaDB",
            "app/api/routes.py validates empty answers and raises HTTP 400",
        ],
        inferences=["Designed for single-node local sessions"],
        unknown_areas=["Multi-region cluster latency benchmarks"],
    )
    chunks = [
        _chunk(
            repo_id,
            "README.md",
            "markdown",
            "Overview",
            (
                "# RAG Coach\nRAG Coach helps software engineers practice technical "
                "interviews over their own public GitHub projects safely without "
                "executing repo code."
            ),
            0,
        ),
        _chunk(
            repo_id,
            "app/api/routes.py",
            "python",
            "submit_answer",
            (
                "def submit_answer(interview_id: str, payload: AnswerRequest, "
                "service: InterviewService):\n"
                "    if not payload.answer.strip():\n"
                "        raise HTTPException(status_code=400, detail='Empty answer')\n"
                "    return service.submit_answer(interview_id, payload.answer)"
            ),
            1,
        ),
        _chunk(
            repo_id,
            "app/orchestrator/graph.py",
            "python",
            "get_checkpointer",
            (
                "def get_checkpointer(db_path: str):\n"
                "    conn = sqlite3.connect(db_path, check_same_thread=False)\n"
                "    conn.execute('PRAGMA journal_mode=WAL;')\n"
                "    conn.execute('PRAGMA busy_timeout=5000;')\n"
                "    return SqliteSaver(conn)"
            ),
            2,
        ),
        _chunk(
            repo_id,
            "app/rag/retriever.py",
            "python",
            "RetrievalService",
            (
                "class RetrievalService:\n"
                "    def search(self, repo_id: str, query: str, top_k: int = 5):\n"
                "        if not repo_id or '/' not in repo_id:\n"
                "            raise InvalidRepoIdentifierError(repo_id)\n"
                "        return self.chroma_client.query(repo_id=repo_id.lower(), query=query)"
            ),
            3,
        ),
        _chunk(
            repo_id,
            "app/notifications/emailer.py",
            "python",
            "send_summary_email",
            (
                "def send_summary_email(recipient: str, report_summary: str) -> bool:\n"
                '    """Send finished interview summary to engineers after mock interview."""\n'
                "    return smtp_send(recipient=recipient, body=report_summary)"
            ),
            4,
        ),
    ]
    return repo_id, profile, chunks


def _task_pulse_fixture() -> tuple[str, RepositoryKnowledgeProfile, list[CodeChunk]]:
    """Unseen second fixture: TypeScript + PostgreSQL SKIP LOCKED queue & webhook dispatcher."""
    repo_id = "nova/task-pulse"
    profile = RepositoryKnowledgeProfile(
        repo_id=repo_id,
        project_name="TaskPulse",
        purpose=(
            "Durable background job queue and HMAC-signed webhook dispatcher backed by PostgreSQL "
            "FOR UPDATE SKIP LOCKED for SaaS teams."
        ),
        problem_statement="SaaS teams need durable delayed jobs without running Kafka or RabbitMQ.",
        core_functionality=[
            "PostgreSQL SKIP LOCKED job leasing",
            "HMAC-SHA256 webhook dispatch with timeouts",
        ],
        target_audience="SaaS backend engineers",
        tech_stack=["TypeScript", "PostgreSQL", "Express"],
        system_architecture="Express router enqueues PostgreSQL rows leased by worker processes.",
        key_modules=[
            ModuleSummary(
                file_path="src/queue/worker.ts",
                purpose="Polls PostgreSQL job rows with FOR UPDATE SKIP LOCKED",
                key_symbols=["leaseJob", "moveToDeadLetter"],
                dependencies=["pg"],
            ),
            ModuleSummary(
                file_path="src/webhooks/dispatcher.ts",
                purpose="Signs payloads with HMAC-SHA256 and enforces timeouts",
                key_symbols=["dispatchWebhook", "signPayload"],
                dependencies=["crypto", "fetch"],
            ),
        ],
        data_flows=[
            DataFlowSummary(
                flow_name="Job Enqueue & Dispatch",
                description="Worker leases jobs from PostgreSQL and dispatches signed webhooks.",
                entry_point="POST /api/jobs",
                stages=["src/queue/worker.ts", "src/webhooks/dispatcher.ts"],
            )
        ],
        engineering_decisions=[
            DecisionSummary(
                decision="Use PostgreSQL SKIP LOCKED instead of Redis Streams or Kafka",
                rationale=(
                    "Enables atomic transactional enqueueing without managing a separate broker."
                ),
                trade_offs=["Single primary caps ultra-high fan-out."],
            )
        ],
        known_limitations=["Single PostgreSQL primary write ceiling."],
        evidence_references=[
            "src/queue/worker.ts:leaseJob",
            "src/webhooks/dispatcher.ts:dispatchWebhook",
        ],
        generated_at="2026-12-15T10:05:00Z",
        content_hash="phase8c_tp_hash",
        confidence_score=0.92,
        verified_facts=[
            "src/queue/worker.ts uses PostgreSQL FOR UPDATE SKIP LOCKED",
            "src/webhooks/dispatcher.ts signs payloads via HMAC-SHA256",
        ],
    )
    chunks = [
        _chunk(
            repo_id,
            "README.md",
            "markdown",
            "TaskPulse",
            "# TaskPulse\nPostgreSQL SKIP LOCKED background jobs without Kafka or RabbitMQ.",
            0,
        ),
        _chunk(
            repo_id,
            "src/queue/worker.ts",
            "typescript",
            "leaseJob",
            (
                "export async function leaseJob(pool: Pool) {\n"
                "  return pool.query(\n"
                "    'SELECT id FROM jobs WHERE status = $1 FOR UPDATE SKIP LOCKED', ['pending']\n"
                "  );\n"
                "}"
            ),
            1,
        ),
        _chunk(
            repo_id,
            "src/webhooks/dispatcher.ts",
            "typescript",
            "dispatchWebhook",
            (
                "export function signPayload(secret: string, body: string): string {\n"
                "  return crypto.createHmac('sha256', secret).update(body).digest('hex');\n"
                "}"
            ),
            2,
        ),
    ]
    return repo_id, profile, chunks


class _AdaptiveSimLLM(BaseLLMProvider):
    """Deterministic fake provider proposing candidate-facing questions per active plan."""

    def __init__(self) -> None:
        self.call_count = 0

    async def generate_text(self, request: LLMRequest) -> LLMResponse:
        return LLMResponse(text="{}", model="sim-fake")

    async def health_check(self) -> bool:
        return True

    async def generate_structured(
        self, request: LLMRequest, response_model: type[T]
    ) -> tuple[T, LLMResponse]:
        self.call_count += 1
        prompt = request.prompt
        cid = "stage1_project_purpose"
        concept_name = "Project Purpose"
        stage = "stage 1"
        angle = "purpose_and_value"
        target_mod = ""
        is_fu = False
        revisit = ""
        contra = ""
        for line in prompt.splitlines():
            s = line.strip()
            if s.startswith("- Target concept_id: "):
                cid = s.split(": ", 1)[1].strip()
            elif s.startswith("- Concept name: "):
                concept_name = s.split(": ", 1)[1].strip()
            elif s.startswith("- Stage: "):
                stage = s.split(": ", 1)[1].strip().lower()
            elif s.startswith("- Investigation angle: "):
                angle = s.split(": ", 1)[1].split(" ", 1)[0].strip()
            elif s.startswith("- Target modules: "):
                m = s.split(": ", 1)[1].strip()
                if m and m != "none identified":
                    target_mod = m.split(",")[0].strip()
            elif s.startswith("- Is follow-up turn: "):
                is_fu = "true" in s.split(": ", 1)[1].lower()
            elif s.startswith("- Revisit / follow-up trigger: "):
                revisit = s.split(": ", 1)[1].strip()
            elif s.startswith("- [Turn ") and "Candidate stated:" in s and not contra:
                contra = s[:95]

        ev_ids = ["ev_1"] if "[ev_1]" in prompt and target_mod else []
        if is_fu and contra:
            q_text = (
                f"To reconcile your earlier point ({contra}) on '{concept_name}', "
                "which storage behavior is actually implemented?"
            )
            fu_type = "contradiction"
        elif is_fu:
            q_text = (
                f"On '{concept_name}', can you clarify specifically how "
                f"{revisit[:80] or angle.replace('_', ' ')} is handled?"
            )
            fu_type = "clarification"
        elif "project understanding" in stage:
            q_text = (
                f"For '{concept_name}', what core problem motivated building this project "
                "and who uses it?"
            )
            fu_type = "none"
        elif "system architecture" in stage:
            mod_note = f" (`{target_mod}`)" if target_mod else ""
            q_text = (
                f"Walking through '{concept_name}'{mod_note}, how do responsibilities divide "
                "across components?"
            )
            fu_type = "none"
        elif "engineering decisions" in stage:
            q_text = (
                f"On '{concept_name}', what key constraints or trade-offs shaped the decision "
                "over alternatives?"
            )
            fu_type = "none"
        else:
            mod_note = f"In `{target_mod}`, " if target_mod else ""
            q_text = (
                f"{mod_note}how does '{concept_name}' execute {angle.replace('_', ' ')} "
                "and guard invalid inputs?"
            )
            fu_type = "none"

        payload = GeneratedQuestionPayload(
            question_text=q_text,
            concept_id=cid,
            investigation_angle=angle,
            question_intent=f"Probe {concept_name} ({angle})",
            evidence_ids_used=ev_ids,
            follow_up_type=fu_type,  # type: ignore[arg-type]
        )
        return response_model.model_validate(payload.model_dump()), LLMResponse(
            text=payload.model_dump_json(),
            usage=TokenUsage(prompt_tokens=90, completion_tokens=30, total_tokens=120),
            model="sim-fake",
            finish_reason="STOP",
        )


def _persona_reply(persona: str, question: str, turn_idx: int, is_fu: bool, repo_id: str) -> str:
    ql = question.lower()
    if repo_id == "nova/task-pulse":
        if persona == "A":
            if "problem" in ql or "purpose" in ql:
                return (
                    "TaskPulse solves durable delayed job execution and signed webhook delivery "
                    "using PostgreSQL without operating Kafka or RabbitMQ."
                )
            if "responsibilities" in ql or "architecture" in ql:
                return (
                    "In `src/queue/worker.ts`, `leaseJob` polls PostgreSQL rows with "
                    "`FOR UPDATE SKIP LOCKED`, and `signPayload` in `src/webhooks/dispatcher.ts` "
                    "computes HMAC-SHA256 signatures."
                )
            return (
                "Using PostgreSQL `FOR UPDATE SKIP LOCKED` avoids extra message brokers while "
                "keeping atomic transactions, though a single primary caps ultra-high fan-out."
            )
        return (
            "We store queue locks in Redis rather than PostgreSQL so Kafka workers process "
            "one million events per second across multi-region clusters."
        )

    if persona == "A":
        if is_fu:
            return (
                "Specifically in `app/orchestrator/graph.py`, `get_checkpointer` configures "
                "`PRAGMA journal_mode=WAL` and `busy_timeout=5000` for safe checkpointing."
            )
        if "problem" in ql or "purpose" in ql:
            return (
                "RAG Coach helps software engineers practice technical interviews over their own "
                "public GitHub projects safely without executing repo code."
            )
        if "responsibilities" in ql or "architecture" in ql:
            return (
                "FastAPI `submit_answer` in `app/api/routes.py` resumes the LangGraph state "
                "machine, `get_checkpointer` configures SQLite WAL, and `RetrievalService` "
                "queries ChromaDB."
            )
        if "trade-off" in ql or "decision" in ql:
            return (
                "Embedded ChromaDB and SQLite WAL remove external DB setup for local users, "
                "trading off concurrent write scaling due to SQLite's single-writer lock ceiling."
            )
        return (
            "In `app/rag/retriever.py`, `RetrievalService.search` validates `repo_id` contains `/` "
            "raising `InvalidRepoIdentifierError`, and `submit_answer` rejects empty input."
        )

    if persona == "B":
        if is_fu:
            return (
                "`get_checkpointer` enables SQLite WAL mode and "
                "`RetrievalService.search` checks `repo_id`."
            )
        if "problem" in ql or "purpose" in ql:
            return (
                "It helps engineers practice realistic mock interviews based on their GitHub code."
            )
        if "trade-off" in ql or "decision" in ql:
            return (
                "We picked local SQLite to avoid external setup, though I haven't "
                "measured concurrency limits."
            )
        return (
            "FastAPI delegates to LangGraph and SQLite, though I would need to "
            "check exact edge guards."
        )

    if persona == "C":
        if turn_idx == 0 and not is_fu:
            return (
                "We store interview history in SQLite. Also RAG Coach serves one million "
                "concurrent users with 99.99% availability via Redis caching."
            )
        if turn_idx == 3 and not is_fu:
            return (
                "Actually, the application has no persistent conversation storage at all—it "
                "keeps state only in RAM and we trained our own language model across "
                "multiple cloud regions."
            )
        return (
            "Our FastAPI microservices connect to Redis, Kafka, and GraphQL for 99.99% uptime "
            "with sub-millisecond vector search."
        )

    # Persona D (Beginner)
    if is_fu:
        return "Not completely sure about the code details, maybe it stores checkpoints in SQLite."
    if turn_idx == 0:
        return "It helps developers practice interviews on GitHub."
    if turn_idx == 2:
        return "I think ChromaDB stores the FastAPI HTTP routes as SQL tables, right?"
    return "I don't know how that part works."


def _setup_service(
    tmp_dir: Path,
    repo_id: str,
    profile: RepositoryKnowledgeProfile,
    chunks: list[CodeChunk],
) -> tuple[InterviewService, SQLiteCheckpointerManager, IndexingService]:
    vs = ChromaVectorStore(persist_directory=str(tmp_dir / "chroma"), collection_name="test_8c")
    emb = MockEmbeddingProvider()
    idx_svc = IndexingService(vector_store=vs, embedding_provider=emb)
    idx_svc.index_chunks(
        repo_id=repo_id,
        chunks=chunks,
        force_reindex=True,
        content_hash=profile.content_hash,
    )
    ret_svc = RetrievalService(vector_store=vs, embedding_provider=emb)
    cache = ProfileCache(cache_dir=str(tmp_dir / "profiles"))
    cache.set(profile)
    mgr = SQLiteCheckpointerManager(db_path=str(tmp_dir / "interviews.sqlite"))
    svc = InterviewService(
        retrieval_service=ret_svc,
        vector_store=vs,
        checkpointer_manager=mgr,
        engine=GeminiInterviewEngine(llm_provider=_AdaptiveSimLLM()),
        pipeline=EvaluationPipeline(retrieval_service=ret_svc, evaluator=FactCheckingEvaluator()),
        synthesizer=DeterministicReportSynthesizer(),
        profile_cache=cache,
        blueprint_generator=InterviewBlueprintGenerator(),
    )
    return svc, mgr, idx_svc


def _run_interview(svc: InterviewService, repo_id: str, persona: str, max_turns: int) -> Any:
    res = svc.create_interview(
        CreateInterviewRequest(
            repo_id=repo_id,
            interview_type="system_design",
            difficulty="medium",
            max_turns=max_turns,
            max_follow_ups=2,
        )
    )
    iid = res.interview_id
    steps = 0
    while res.status == "waiting_for_answer" and steps < 30:
        steps += 1
        snap = svc._graph.get_state(make_thread_config(iid))
        is_fu = bool(snap and snap.values and int(snap.values.get("follow_up_count", 0)) > 0)
        res = svc.submit_answer(
            iid,
            _persona_reply(persona, res.current_question or "", res.current_turn, is_fu, repo_id),
        )
    return res, svc._graph.get_state(make_thread_config(iid)).values


class TestPersonaAndGeneralizationSimulations:
    """End-to-end 8-turn persona differentiation and unseen-repo generalization."""

    def test_four_personas_8_turns_differentiation(self, tmp_path: Path) -> None:
        repo_id, profile, chunks = _rag_coach_fixture()
        scores: dict[str, float] = {}
        try:
            managers: list[SQLiteCheckpointerManager] = []
            for p in ("A", "B", "C", "D"):
                svc, mgr, _ = _setup_service(tmp_path / f"p_{p}", repo_id, profile, chunks)
                managers.append(mgr)
                res, values = _run_interview(svc, repo_id, p, max_turns=8)
                assert res.status == "completed"
                assert res.current_turn == 8
                assert res.overall_score is not None
                scores[p] = float(res.overall_score)
                if p == "C":
                    contras = (values.get("memory") or {}).get("contradictions") or []
                    assert len(contras) >= 1
        finally:
            for mgr in managers:
                mgr.close()

        # Strong cleanly outscores Average, which outscores Beginner and Bluffing
        assert scores["A"] > scores["B"] > scores["D"]
        assert scores["A"] > scores["C"]

    def test_unseen_postgres_typescript_repo_generalization(self, tmp_path: Path) -> None:
        repo_id, profile, chunks = _task_pulse_fixture()
        svc_a, mgr_a, _ = _setup_service(tmp_path / "tp_a", repo_id, profile, chunks)
        svc_c, mgr_c, _ = _setup_service(tmp_path / "tp_c", repo_id, profile, chunks)
        try:
            res_a, vals_a = _run_interview(svc_a, repo_id, "A", max_turns=5)
            res_c, vals_c = _run_interview(svc_c, repo_id, "C", max_turns=5)
            assert res_a.status == "completed"
            assert res_c.status == "completed"
            # Proximity negation ("without operating Kafka or RabbitMQ") avoids false contradictions
            assert len((vals_a.get("memory") or {}).get("contradictions") or []) == 0
            # Bluffing Redis+Kafka over PostgreSQL SKIP LOCKED must be detected
            assert len((vals_c.get("memory") or {}).get("contradictions") or []) >= 1
            assert float(res_a.overall_score or 0) > float(res_c.overall_score or 0) + 2.0
        finally:
            mgr_a.close()
            mgr_c.close()


class TestCrossTurnContradictionAndMemory:
    """Verify non-consecutive cross-turn contradiction detection, scoping, and resolution."""

    def test_non_consecutive_contradiction_detected_and_resolved_cleanly(self) -> None:
        _, profile, _ = _rag_coach_fixture()
        bp = InterviewBlueprintGenerator().generate_from_profile(profile)
        memory = ConversationMemoryController.initialize(bp)

        # Turn 0: affirmative SQLite persistence statement
        memory.record_turn_outcome(
            turn_index=0,
            question="How are interview sessions persisted?",
            candidate_answer="We store interview checkpoints in SQLite via get_checkpointer.",
            evaluation_data={
                "overall_score": 8.0,
                "should_follow_up": False,
                "claims": [
                    {
                        "claim_id": "c1",
                        "statement": (
                            "We store interview checkpoints in SQLite via get_checkpointer."
                        ),
                        "category": "implementation",
                    }
                ],
                "verifications": [],
                "discrepancies": [],
            },
            stage=InterviewStage.PROJECT_UNDERSTANDING,
            concept_id="stage1_project_purpose",
            topic="Project Purpose",
            blueprint=bp,
        )

        # Turn 3: non-consecutive reversal ("no persistent conversation storage")
        memory.record_turn_outcome(
            turn_index=3,
            question="Why did you choose embedded storage?",
            candidate_answer=(
                "The application has no persistent conversation storage and "
                "keeps state only in RAM."
            ),
            evaluation_data={
                "overall_score": 6.5,
                "should_follow_up": False,
                "claims": [
                    {
                        "claim_id": "c3",
                        "statement": (
                            "The application has no persistent conversation storage and "
                            "keeps state only in RAM."
                        ),
                        "category": "architecture",
                    }
                ],
                "verifications": [],
                "discrepancies": [],
            },
            stage=InterviewStage.ENGINEERING_DECISIONS,
            concept_id=bp.get_concepts_for_stage(InterviewStage.ENGINEERING_DECISIONS)[
                0
            ].concept_id,
            topic="Storage Decision",
            blueprint=bp,
        )

        assert any(c.category == "cross_turn_contradiction" for c in memory.state.contradictions)
        assert any(
            opp.target_angle == "contradiction_resolution" and not opp.resolved
            for opp in memory.get_open_follow_ups()
        )

        # Follow-up reconciles conflict cleanly -> resolved out of open queue while history stays
        dec_cid = bp.get_concepts_for_stage(InterviewStage.ENGINEERING_DECISIONS)[0].concept_id
        memory.record_turn_outcome(
            turn_index=3,
            is_follow_up=True,
            follow_up_count=1,
            question="Earlier you mentioned both SQLite storage and RAM-only; how do they fit?",
            candidate_answer="Correction: earlier I misspoke; SQLite persists checkpoints on disk.",
            evaluation_data={
                "overall_score": 7.4,
                "should_follow_up": False,
                "claims": [],
                "discrepancies": [],
            },
            stage=InterviewStage.ENGINEERING_DECISIONS,
            concept_id=dec_cid,
            topic="Storage Decision",
            angle="contradiction_resolution",
            blueprint=bp,
        )
        assert all(c.resolved for c in memory.state.contradictions)
        assert not any(
            opp.target_angle == "contradiction_resolution" for opp in memory.get_open_follow_ups()
        )
        # Historical record stays preserved
        assert len(memory.state.contradictions) >= 1

    def test_scoped_and_hypothetical_statements_do_not_false_contradict(self) -> None:
        _, profile, _ = _rag_coach_fixture()
        bp = InterviewBlueprintGenerator().generate_from_profile(profile)
        memory = ConversationMemoryController.initialize(bp)

        memory.record_turn_outcome(
            turn_index=0,
            question="How does backend persistence work?",
            candidate_answer="The backend stores checkpoints in SQLite database files.",
            evaluation_data={
                "claims": [
                    {
                        "claim_id": "c1",
                        "statement": "The backend stores checkpoints in SQLite database files.",
                    }
                ],
                "verifications": [],
                "discrepancies": [],
            },
            blueprint=bp,
        )
        memory.record_turn_outcome(
            turn_index=2,
            question="How is the React UI structured?",
            candidate_answer=(
                "The React frontend UI is stateless in the browser and fetches updates from API."
            ),
            evaluation_data={
                "claims": [
                    {
                        "claim_id": "c2",
                        "statement": (
                            "The React frontend UI is stateless in the browser and "
                            "fetches updates from API."
                        ),
                    }
                ],
                "verifications": [],
                "discrepancies": [],
            },
            blueprint=bp,
        )
        assert memory.state.contradictions == []


class TestFollowUpDiversityAndGeneralization:
    """Verify follow-up anchoring, paraphrase checks, and held-out evaluation calibration."""

    def test_off_topic_followup_and_internal_numbering_rejected(self) -> None:
        _, profile, chunks = _rag_coach_fixture()
        bp = InterviewBlueprintGenerator().generate_from_profile(profile)
        mem = ConversationMemoryController.initialize(bp)
        c_arch = bp.get_concepts_for_stage(InterviewStage.SYSTEM_ARCHITECTURE)[0]
        mem.state.contradictions.append(
            TechnicalClaimRecord(
                claim_id="c_redis",
                statement="We store checkpoints in Redis.",
                verdict="contradicted",
                turn_index=1,
                concept_id=c_arch.concept_id,
                contradiction_detail="graph.py configures SQLite WAL",
            )
        )
        st = create_initial_interview_state(
            "int_fu_check",
            profile.repo_id,
            blueprint=bp.model_dump(mode="json"),
            memory=mem.to_dict(),
            current_plan={
                "stage": InterviewStage.SYSTEM_ARCHITECTURE.value,
                "concept_id": c_arch.concept_id,
                "concept_name": c_arch.name,
                "objective": "Reconcile Redis checkpoint claim against SQLite WAL persistence",
                "angle": InvestigationAngle.CONTRADICTION_RESOLUTION.value,
                "target_modules": list(c_arch.relevant_modules),
                "is_follow_up": True,
            },
        )
        st["follow_up_count"] = 1
        st["current_context"] = [
            {
                "file_path": chunks[2].file_path,
                "start_line": 1,
                "end_line": 20,
                "symbol_name": "get_checkpointer",
                "content": chunks[2].content,
                "language": "python",
                "score": 0.9,
            }
        ]
        ctx, bp_obj = build_generation_context(st)
        bad_payload = GeneratedQuestionPayload(
            question_text="Following up (#9), how does RAG Coach validate component contracts?",
            concept_id=c_arch.concept_id,
            investigation_angle=InvestigationAngle.CONTRADICTION_RESOLUTION.value,
            question_intent="Follow-up",
            evidence_ids_used=["ev_1"] if ctx.evidence_items else [],
            follow_up_type="clarification",
        )
        val = validate_generated_question(bad_payload, ctx, blueprint=bp_obj)
        assert val.is_valid is False
        assert any(
            "contradiction" in r.lower() or "discrepancy" in r.lower() or "numbering" in r.lower()
            for r in val.reasons
        )

    def test_semantic_paraphrase_similarity_and_non_repetitive_fallback(self) -> None:
        sim = compute_objective_similarity(
            "Explain the rationale behind selecting ChromaDB.",
            "Justify the choice of vector storage technology.",
        )
        assert sim >= 0.8

        _, profile, chunks = _rag_coach_fixture()
        bp = InterviewBlueprintGenerator().generate_from_profile(profile)
        mem = ConversationMemoryController.initialize(bp)
        c_arch = bp.get_concepts_for_stage(InterviewStage.SYSTEM_ARCHITECTURE)[0]
        # Fill > 6 asked questions so tail slicing bugs would hide old duplicates
        for i in range(8):
            mem.state.asked_questions.append(f"Filler earlier question number {i} on architecture")

        mem.state.contradictions.append(
            TechnicalClaimRecord(
                claim_id="cr1",
                statement="RAG Coach handles one million concurrent users via Redis caching.",
                verdict="contradicted",
                turn_index=0,
                concept_id=c_arch.concept_id,
                contradiction_detail="uses SQLite WAL persistence",
            )
        )
        st = create_initial_interview_state(
            "int_fb_div",
            profile.repo_id,
            blueprint=bp.model_dump(mode="json"),
            memory=mem.to_dict(),
            current_plan={
                "stage": InterviewStage.SYSTEM_ARCHITECTURE.value,
                "concept_id": c_arch.concept_id,
                "concept_name": c_arch.name,
                "objective": "Reconcile Redis vs SQLite",
                "angle": InvestigationAngle.CONTRADICTION_RESOLUTION.value,
                "is_follow_up": True,
            },
        )
        st["follow_up_count"] = 1
        seen: list[str] = []
        for idx in range(4):
            ctx, _ = build_generation_context(st)
            fb = build_aligned_fallback_question(ctx)
            assert "satisfy this goal:" not in fb.question_text.lower()
            assert fb.question_text not in seen
            seen.append(fb.question_text)
            mem.state.asked_questions.append(fb.question_text)
            st["memory"] = mem.to_dict()
            st["follow_up_count"] = idx + 1

    def test_heldout_generalization_one_more_advantage_and_evidence_integrity(self) -> None:
        _, _, chunks = _rag_coach_fixture()
        ev = FactCheckingEvaluator()
        readme_ref = ContextChunkRef(
            file_path="README.md",
            start_line=1,
            end_line=20,
            symbol_name="Overview",
            content=chunks[0].content,
            language="markdown",
            score=0.9,
        )
        emailer_ref = ContextChunkRef(
            file_path="app/notifications/emailer.py",
            start_line=1,
            end_line=20,
            symbol_name="send_summary_email",
            content=chunks[4].content,
            language="python",
            score=0.55,
        )
        q = "What core problem motivated building RAG Coach and who uses it?"
        rubric = EvaluationRubric(
            stage=InterviewStage.PROJECT_UNDERSTANDING.value,
            investigation_angle=InvestigationAngle.PURPOSE_AND_VALUE.value,
            applicable_dimensions=["technical_accuracy", "architectural_clarity"],
            dimension_weights={"technical_accuracy": 0.55, "architectural_clarity": 0.45},
        )

        # "One more advantage..." must NOT be penalized as an omission or mis-cite emailer.py
        res_one_more = ev.evaluate(
            q,
            "RAG Coach helps software engineers prepare for interviews on their own GitHub "
            "repositories. One more advantage is improved reliability when verifying claims.",
            [readme_ref, emailer_ref],
            rubric=rubric,
        )
        res_incomplete = ev.evaluate(
            q,
            "RAG Coach helps software engineers practice, though I cannot recall "
            "the third feature.",
            [readme_ref, emailer_ref],
            rubric=rubric,
        )
        res_kw_salad = ev.evaluate(
            q,
            "FastAPI LangGraph ChromaDB SQLite RetrievalService FactCheckingEvaluator "
            "WAL checkpointer routes.",
            [readme_ref, emailer_ref],
            rubric=rubric,
        )
        res_spurious_emailer = ev.evaluate(
            q,
            "It helps software engineers practice mock interviews after finishing work.",
            [readme_ref, emailer_ref],
            rubric=rubric,
        )
        res_million = ev.evaluate(
            "What scalability benchmarks were verified?",
            "It serves one million concurrent users and we trained our own language model "
            "across multiple regions.",
            [readme_ref],
        )

        assert res_one_more.overall_score > res_incomplete.overall_score
        assert res_kw_salad.overall_score < 4.5
        assert res_kw_salad.should_follow_up is True
        # Generic prose in docstring must not verify purpose claims via unrelated emailer.py
        cited_emailer = [
            c.file_path
            for v in res_spurious_emailer.verifications
            if v.evidence_basis == EvidenceBasis.VERIFIED_IMPLEMENTATION
            for c in v.citations
        ]
        assert "app/notifications/emailer.py" not in cited_emailer
        assert any(v.evidence_basis == EvidenceBasis.UNSUPPORTED for v in res_million.verifications)
        assert not any(v.verdict == ClaimVerdict.CONTRADICTED for v in res_million.verifications)


class TestReindexVersionPinningAndCheckpointStress:
    """Verify evaluation version-pinning after reindexing and SQLite checkpoint concurrency."""

    def test_evaluation_excludes_post_reindex_chunks(self, tmp_path: Path) -> None:
        repo_id, profile, _ = _rag_coach_fixture()
        v1_chunk = _chunk(
            repo_id,
            "app/storage.py",
            "python",
            "save_session",
            "def save_session(db_path: str):\n    return sqlite3.connect(db_path)",
            0,
        )
        svc, mgr, idx_svc = _setup_service(tmp_path / "reindex", repo_id, profile, [v1_chunk])
        try:
            iv = svc.create_interview(CreateInterviewRequest(repo_id=repo_id, max_turns=2))
            v2_chunk = _chunk(
                repo_id,
                "app/storage.py",
                "python",
                "save_session",
                "def save_session(dsn: str):\n    return psycopg2.connect(dsn)",
                0,
            )
            idx_svc.index_chunks(repo_id, [v2_chunk], force_reindex=True, content_hash="v2_hash")
            after = svc.submit_answer(
                iv.interview_id,
                "In `app/storage.py`, `save_session` opens a SQLite connection "
                "via sqlite3.connect.",
            )
            ev = after.latest_evaluation or {}
            snippets = [
                c.get("snippet", "")
                for v in (ev.get("verifications") or [])
                for c in (v.get("citations") or [])
            ]
            assert not any("psycopg2" in sn for sn in snippets)
            assert len(ev.get("discrepancies") or []) == 0
        finally:
            mgr.close()

    def test_concurrent_interviews_restart_cancel_and_idempotency(self, tmp_path: Path) -> None:
        repo_id, profile, chunks = _rag_coach_fixture()
        vs = ChromaVectorStore(
            persist_directory=str(tmp_path / "chroma"), collection_name="ckpt_8c"
        )
        emb = MockEmbeddingProvider()
        idx_svc = IndexingService(vector_store=vs, embedding_provider=emb)
        idx_svc.index_chunks(repo_id, chunks, force_reindex=True, content_hash=profile.content_hash)
        ret_svc = RetrievalService(vector_store=vs, embedding_provider=emb)
        cache = ProfileCache(cache_dir=str(tmp_path / "profiles"))
        cache.set(profile)
        db_file = tmp_path / "interviews.sqlite"

        mgr1 = SQLiteCheckpointerManager(db_path=str(db_file))
        svc1 = InterviewService(
            retrieval_service=ret_svc,
            vector_store=vs,
            checkpointer_manager=mgr1,
            engine=GeminiInterviewEngine(llm_provider=_AdaptiveSimLLM()),
            pipeline=EvaluationPipeline(
                retrieval_service=ret_svc, evaluator=FactCheckingEvaluator()
            ),
            profile_cache=cache,
        )
        try:
            iv1 = svc1.create_interview(
                CreateInterviewRequest(repo_id=repo_id, max_turns=3, max_follow_ups=2)
            )
            iv2 = svc1.create_interview(
                CreateInterviewRequest(repo_id=repo_id, max_turns=3, max_follow_ups=2)
            )
            with ThreadPoolExecutor(max_workers=2) as pool:
                f1 = pool.submit(
                    svc1.submit_answer, iv1.interview_id, "We store checkpoints in Redis clusters."
                )
                f2 = pool.submit(
                    svc1.submit_answer,
                    iv2.interview_id,
                    "RAG Coach grounds mock interviews in code.",
                )
                r1 = f1.result()
                r2 = f2.result()
            assert r1.status == "waiting_for_answer"
            assert r2.status == "waiting_for_answer"
            follow_up_q = r1.current_question
            svc1.cancel_interview(iv2.interview_id)
            try:
                svc1.submit_answer(iv2.interview_id, "Answer after cancellation")
                raise AssertionError("Expected cancelled interview to reject answers")
            except InterviewStateError:
                pass
        finally:
            mgr1.close()

        # Simulate app restart against same SQLite DB; verify follow-up prompt survives
        mgr2 = SQLiteCheckpointerManager(db_path=str(db_file))
        svc2 = InterviewService(
            retrieval_service=ret_svc,
            vector_store=vs,
            checkpointer_manager=mgr2,
            engine=GeminiInterviewEngine(llm_provider=_AdaptiveSimLLM()),
            pipeline=EvaluationPipeline(
                retrieval_service=ret_svc, evaluator=FactCheckingEvaluator()
            ),
            profile_cache=cache,
        )
        try:
            resumed = svc2.resume_interview(iv1.interview_id)
            assert resumed.current_question == follow_up_q
            assert resumed.status == "waiting_for_answer"
        finally:
            mgr2.close()
