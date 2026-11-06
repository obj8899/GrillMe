# GrillMe — System Architecture

This document describes the architectural design of **GrillMe**. It details system components, data flow, the Retrieval-Augmented Generation (RAG) pipeline, the LangGraph interview orchestration workflow, the proposed technology stack, key design trade-offs, security considerations, and the benchmark-based evaluation strategy.

---

## 1. High-Level System Architecture

GrillMe is structured into decoupled functional layers:
1. **Presentation Layer:** A clean chat and reporting user interface (React + Vite, developed in Phase 6 after the core backend flow is verified).
2. **API & Orchestration Layer:** FastAPI service managing sessions, endpoints, and LangGraph workflow execution with persistent state checkpointing.
3. **Ingestion & Knowledge Engine:** Git cloning, file filtering, language-specific parsing (Python and JavaScript/TypeScript initially, with fallback text chunking), and embedding generation.
4. **Retrieval & Fact-Checking Engine (RAG):** ChromaDB local vector storage (accessed via a clean storage abstraction) alongside keyword/symbol indexing to supply ground-truth evidence.
5. **LLM & Evaluation Services:** Prompt templates, question generators, fact-checking evaluators, and report synthesizers grounded in a verified benchmark rubric.

```mermaid
flowchart TD
    subgraph Client["Client Tier (Phase 6)"]
        UI["Web UI (React + Vite Chat & Report Viewer)"]
    end

    subgraph Backend["Backend API Tier (FastAPI)"]
        API["API Router / Session Manager"]
        Orchestrator["LangGraph Interview Engine"]
    end

    subgraph Ingestion["Ingestion & Indexing Pipeline"]
        GitFetcher["Git Repo Fetcher (Clone / Public API)"]
        Filter["File Filter & Cleaner (.gitignore, binaries)"]
        Chunker["Code Chunker (Python, JS/TS + Fallback Text)"]
        Embedder["Embedding Generator"]
    end

    subgraph Storage["Storage & Retrieval (RAG)"]
        StorageInterface["VectorStore Abstraction Interface"]
        ChromaDB["ChromaDB (Sole Local Vector Store for v1)"]
        BM25Index["Keyword / Symbol Index"]
        SessionStore["Relational Session DB (SQLite: Sessions & Reports)"]
        GraphCheckpointer["LangGraph SQLite Checkpointer (Graph State)"]
    end

    subgraph LLMTier["External Intelligence"]
        LLM["LLM Provider (Pluggable: OpenAI / Gemini / Anthropic)"]
    end

    UI <-->|HTTP / Streaming API| API
    API --> GitFetcher
    GitFetcher --> Filter --> Chunker --> Embedder --> StorageInterface
    StorageInterface --> ChromaDB
    Chunker --> BM25Index

    API <--> Orchestrator
    Orchestrator <-->|Hybrid Retrieval| StorageInterface
    Orchestrator <--> BM25Index
    Orchestrator <-->|Prompt / Completion| LLM
    Orchestrator <-->|State Checkpoints| GraphCheckpointer
    API <-->|Metadata & Final Reports| SessionStore
```

---

## 2. Main Components and Their Responsibilities

| Component | Responsibility |
|---|---|
| **Web Frontend (React + Vite)** | Captures repository URL, displays ingestion progress, renders real-time interview chat messages, and presents the structured final evaluation report. *Built in Phase 6 after backend flow is verified.* |
| **API Gateway / Backend (FastAPI)** | Manages interview session lifecycle, coordinates background ingestion tasks, provides turn endpoints, handles graph pause/resume transitions, and serves final reports. |
| **Ingestion Worker** | Clones public GitHub repositories into an isolated temporary workspace, applies exclusion filters, and builds an in-memory representation of project structure without executing repository code. |
| **Code Parser & Chunker** | Splits source code and documentation into semantically meaningful chunks. Implements initial syntax-aware parsing for **Python** and **JavaScript/TypeScript**, with an extensible parser interface and **fallback sliding-window text chunking** for other file types. |
| **Retrieval Engine (RAG)** | Performs dense vector search and sparse keyword/symbol matching to retrieve relevant code snippets. Backed by **ChromaDB** as the sole initial local vector store for v1, accessed through a minimal `VectorStore` abstraction interface to allow future engine replacements. *(Do not add Qdrant or other stores in v1).* |
| **LangGraph Orchestrator** | Governs the state machine of the interview: plans topics, generates questions, pauses at turns, persists checkpoints via SQLite, resumes upon receiving candidate answers, routes follow-ups, and aggregates scores. |
| **Answer Evaluator & Fact-Checker** | Assesses the candidate's answers against retrieved ground-truth code, scoring clarity, correctness, identifying weak topics, and noting factual discrepancies using fixed evaluation rubrics. |
| **Report Generator** | Synthesizes cumulative turn scores, evaluator notes, explanations, code references, and retry questions into a comprehensive, actionable performance scorecard. |

---

## 3. Data Flow: Repository Submission to Final Report

```mermaid
sequenceDiagram
    autonumber
    actor Candidate as Candidate
    participant UI as Web Frontend (or API client)
    participant API as Backend API (FastAPI)
    participant Ingest as Ingestion Service
    participant RAG as Retrieval Engine (ChromaDB)
    participant Graph as LangGraph Orchestrator
    participant Checkpoint as SQLite Checkpointer (Graph State)
    participant SessionDB as SQLite Session DB (Metadata)
    participant LLM as LLM Provider

    Candidate->>UI: Submit public GitHub URL
    UI->>API: POST /api/interviews/create { repo_url }
    API->>SessionDB: Create interview record (status=INGESTING)
    API->>Ingest: Trigger ingestion task
    Ingest->>Ingest: Clone repo, filter noise, parse (Python/TS/fallback)
    Ingest->>RAG: Index chunks into ChromaDB & BM25
    Ingest-->>API: Ingestion complete & Repo profile built
    API->>SessionDB: Update interview record (status=IN_PROGRESS)
    API-->>UI: Session Ready

    loop Interview Turns (Topics 1 to N)
        API->>Graph: Advance interview step (session_id, thread_id)
        Graph->>RAG: Fetch module context for current topic
        RAG-->>Graph: Return code snippets
        Graph->>LLM: Generate grounded question
        LLM-->>Graph: Question generated
        Graph->>Checkpoint: Persist checkpoint (PAUSED at await_response)
        Graph-->>API: Yield question
        API-->>UI: Display question to candidate
        
        Note over Candidate,Graph: Graph execution is halted. State safely persisted in SQLite.
        
        Candidate->>UI: Submit technical response
        UI->>API: POST /api/interviews/{id}/message { answer }
        API->>Checkpoint: Load checkpointed state (thread_id)
        API->>Graph: Resume execution with candidate answer
        Graph->>RAG: Retrieve evidence matching candidate's claims
        RAG-->>Graph: Return verification snippets
        Graph->>LLM: Evaluate response accuracy & depth against rubric
        LLM-->>Graph: Evaluation result (Score, Gaps, FollowUpNeeded?)
        alt Answer is vague or factually inaccurate
            Graph->>Graph: Set next action = PROBE_FOLLOW_UP
        else Answer is complete and accurate
            Graph->>Graph: Advance topic index
        end
    end

    Graph->>LLM: Compile comprehensive evaluation report
    LLM-->>Graph: Structured report (scores, weak topics, explanations, retry questions)
    Graph->>SessionDB: Save final report & update status=COMPLETED
    Graph-->>API: Final report ready
    API-->>UI: Display final scorecard, explanations, and retry questions
```

---

## 4. The RAG Pipeline

A naive text-based RAG pipeline fails when applied to source code because code is hierarchical and references are non-local. GrillMe addresses this through structured ingestion, language-specific parsing, and hybrid retrieval:

```
Source Code Files
       │
       ▼
[File Filtering] ──► Removes .git, binaries, tests/vendor if needed, lockfiles
       │
       ▼
[Parsing & Chunking]
       ├── Python (.py) ──────────────► AST / structural function & class chunks
       ├── JS/TS (.js, .jsx, .ts, .tsx)► Structural function, class & export chunks
       └── Unsupported Languages ────► Extensible Fallback Text Chunker (sliding window + overlap)
       │
       ▼
[Metadata Tagging] ──► { file_path, symbol, lines, language, imports }
       │
       ├──► VectorStore Interface ──► ChromaDB (Sole Local Vector Store for v1)
       └──► Sparse Index ────────────► BM25 (Exact symbol, class, and variable names)
```

### 4.1 Ingestion & Filtering Rules
- **Exclude Non-Code:** Images, audio, video, compiled binaries (`.so`, `.pyc`, `.exe`), package manager lockfiles (`package-lock.json`, `poetry.lock`), minified assets (`.min.js`), and vendor trees (`node_modules/`, `venv/`, `vendor/`).
- **Target Files:** Source code files, configuration manifests (`Dockerfile`, `docker-compose.yml`, `pyproject.toml`, `package.json`), and documentation (`README.md`).
- **Size Safeguard:** Single files larger than 100 KB or total repositories exceeding a predefined file limit (e.g., >500 source files for v1) are truncated or flagged to prevent context explosion.
- **Zero Execution Rule:** Cloned files are inspected strictly via static file reading and AST parsing; repository code is never compiled, run, or executed.

### 4.2 Language Parsing Strategy
- **Initial First-Class Languages:**
  - **Python (`.py`):** Structured parsing based on class, function, and async def boundaries with docstrings and signature preservation.
  - **JavaScript / TypeScript (`.js`, `.jsx`, `.ts`, `.tsx`):** Structured parsing preserving exported components, functions, classes, and top-level route/handler declarations.
- **Extensible Fallback Text Chunker:**
  - For configuration files, documentation, and unsupported languages, a configurable sliding-window text chunker with paragraph and line-break preservation is used.
  - The chunker architecture uses an extensible base interface (`BaseCodeChunker`) so that dedicated language parsers can be added incrementally in future releases without redesigning the ingestion pipeline.

### 4.3 Storage Abstraction & ChromaDB
- **Storage Abstraction:** All vector operations (upsert, similarity search, metadata filtering, chunk deletion) are defined through a clean, minimal interface (`VectorStore`), decoupling business logic from the database engine.
- **ChromaDB as Sole Local Vector Store:** For version 1, ChromaDB is the sole local vector store implementation. It runs locally with persistent disk storage (`data/chroma`) without requiring external cloud accounts or Docker daemon setup.
- **Deterministic Chunk IDs:** Chunk IDs are generated deterministically using SHA-256 fingerprints combining canonical repository ID, file path, chunk type, symbol name, and line numbers (`f"{repo_id}:{file_path}:{chunk_type}:{symbol}:{start_line}:{content_hash[:16]}"`), ensuring idempotent re-indexing without duplicate records.
- **Local ONNX Embeddings:** Embeddings are produced locally using `all-MiniLM-L6-v2` (384 dimensions) via ONNX runtime, requiring zero external API keys or PyTorch footprint. A `MockEmbeddingProvider` generates deterministic unit vectors for fast, isolated unit tests.
- **Strict Repository Isolation:** All vector queries enforce explicit repository scoping via metadata filters (`where={"repo_id": repo_id}`), ensuring multi-tenant repository isolation where chunks from one codebase are never leaked into another.
- **No Additional Stores in v1:** Do not implement Qdrant, Pinecone, or other vector stores in v1. The abstraction interface exists purely to allow clean replacement or addition in future iterations.

### 4.4 Hybrid Retrieval
Code queries require both semantic and lexical precision:
- **Dense Vector Retrieval (ChromaDB):** Captures broad concepts (e.g., *"how are payment failures handled?"* -> retrieves retry policies).
- **BM25 / Keyword Retrieval:** Captures exact identifier matches (e.g., `UserRepository`, `authenticate_token`, `DATABASE_URL`).
- Results are merged using Reciprocal Rank Fusion (RRF) before feeding into the LLM context.

---

## 5. LangGraph Interview Workflow & State Persistence

LangGraph provides a stateful, cyclic execution graph that guarantees deterministic control over interview pacing, topic progression, and turn transitions.

```mermaid
stateDiagram-v2
    [*] --> InitializeInterview
    InitializeInterview --> GenerateQuestion
    GenerateQuestion --> PauseAndCheckpoint: Question generated
    
    PauseAndCheckpoint --> AwaitResponse: Persist state to SQLite & yield to API
    AwaitResponse --> ResumeFromCheckpoint: Candidate POSTs answer via API
    
    ResumeFromCheckpoint --> RetrieveEvidence
    RetrieveEvidence --> EvaluateResponse
    
    EvaluateResponse --> RouteNextStep
    
    RouteNextStep --> GenerateQuestion: Next topic or follow-up needed
    RouteNextStep --> GenerateReport: All topics completed or max turns reached
    
    GenerateReport --> [*]
```

### 5.1 The Pause, Checkpoint, and Resume Lifecycle
Because technical interviews are interactive human-in-the-loop conversations over HTTP, the execution graph cannot run synchronously in a single request. GrillMe relies on LangGraph's checkpointer:
1. **Pause & Checkpoint:** When the graph finishes `GenerateQuestion`, it enters `await_answer` and pauses at an interrupt boundary (`interrupt(...)`). LangGraph checkpoints the complete `InterviewState` into the SQLite checkpointer (`SqliteSaver` in `langgraph-checkpoint-sqlite`) keyed by `thread_id=interview_id`. Execution halts, and the generated question is returned to the client (`status="waiting_for_answer"`).
2. **Waiting State:** The backend API remains completely idle and non-blocking between candidate turns. No active threads or processes wait in memory.
3. **Resume & Transition:** When the candidate submits an answer via `POST /api/interviews/{interview_id}/answer`, the API resumes execution with `Command(resume=answer)`. The graph wakes up directly inside `await_answer`, records the response, evaluates it across 3 dimensions via `evaluate_answer`, updates the turn history, and evaluates progression edges.

### 5.2 SQLite Checkpointer vs. Session Data Architecture
GrillMe cleanly distinguishes between graph state checkpointing and application session data:
- **LangGraph SQLite Checkpointer (`data/checkpoints/interviews.sqlite`):** Powered by `langgraph-checkpoint-sqlite>=3.1.0` (`SqliteSaver`). Persists graph execution state (visited nodes, state variables, pending interrupts, turn history) with WAL journal mode.
- **Service & API Layer (`InterviewService`):** Exposes high-level operations (`create_interview`, `get_interview`, `submit_answer`, `cancel_interview`, `resume_interview`) via FastAPI routes under `/api/interviews`.
- **Engine Abstraction (`BaseInterviewEngine`):** Abstract base class decoupling graph orchestration from LLM providers. Phase 3 provides deterministic `MockInterviewEngine` for offline test suites; Phase 4 will connect production LLM providers.

### 5.3 Implemented Interview State Schema (`InterviewState`)
```python
from typing import Any, Literal, TypedDict

InterviewStatus = Literal[
    "created",
    "in_progress",
    "waiting_for_answer",
    "completed",
    "cancelled",
]

class InterviewTurn(TypedDict, total=False):
    turn_index: int
    topic: str
    context_chunks: list[dict[str, Any]]
    question: str
    rubric: dict[str, Any]
    candidate_answer: str | None
    evaluation: dict[str, Any] | None
    is_follow_up: bool
    follow_up_for_turn: int | None
    created_at: str
    answered_at: str | None

class InterviewState(TypedDict):
    interview_id: str
    repo_id: str
    candidate_id: str | None
    status: InterviewStatus
    current_turn: int
    max_turns: int
    current_topic: str | None
    follow_up_count: int
    max_follow_ups: int
    current_context: list[dict[str, Any]]
    current_question: str | None
    current_rubric: dict[str, Any] | None
    latest_answer: str | None
    latest_evaluation: dict[str, Any] | None
    turns: list[InterviewTurn]
    overall_score: float | None
    summary_report: dict[str, Any] | None
    error: str | None
    created_at: str
    updated_at: str
```

---

## 6. Answer Evaluation & Evidence-Based Fact-Checking Architecture (Phase 4)

Phase 4 introduces structured, evidence-grounded evaluation to assess candidate answers against actual repository code. Rather than treating evaluation as an opaque single-prompt LLM call, GrillMe decomposes evaluation into a modular, verifiable pipeline: claim extraction, targeted RAG retrieval, fact-checking against repository evidence, multi-dimensional scoring, and adaptive follow-up routing.

```mermaid
flowchart TD
    subgraph Input["Candidate Input & Context"]
        Answer["Candidate Answer"]
        TurnContext["Turn Context (Topic, Question, Rubric)"]
    end

    subgraph Claims["Claim Extraction"]
        Extractor["Claim Extractor (Entity & Keyword Heuristics / LLM)"]
        ActiveClaims["List of Extracted Claims"]
    end

    subgraph TargetedRAG["Targeted Evidence Retrieval"]
        QueryBuilder["Targeted Query Builder (Entities + Terms)"]
        RetrievalService["Phase 2 RetrievalService (ChromaDB + Scope)"]
        RetrievedEvidence["Retrieved Context Chunks (Scoped by repo_id)"]
    end

    subgraph FactChecking["Fact-Checking & Verification"]
        Verifier["Fact-Checking Evaluator"]
        OrderCheck{"Order of Verification"}
        Contradiction["Contradiction Check (Known Architecture)"]
        Corroboration["Corroboration Check (Symbol / Content Match)"]
        GeneralKnowledge["General Knowledge Filter"]
        Insufficient["Insufficient Evidence Fallback (Unverified)"]
    end

    subgraph Scoring["Multi-Dimensional Scoring & Synthesis"]
        DimensionScorer["Dimension Scorer (1-5 Scale)"]
        TechAcc["Technical Accuracy"]
        ImplDepth["Implementation Depth"]
        ArchClarity["Architectural Clarity"]
        EdgeCases["Edge Case Awareness"]
        ReportSynth["Feedback & Discrepancy Synthesis"]
    end

    subgraph Routing["Adaptive Probing in LangGraph"]
        EnhancedResult["EnhancedEvaluationResult (with Legacy Fields)"]
        RouteCheck{"Contradiction or Acc < 3.0?"}
        ProbeFollowUp["Probe Follow-up (Follow-up Budget Guarded)"]
        NextTopic["Advance to Next Topic"]
    end

    Answer --> Extractor --> ActiveClaims
    ActiveClaims --> QueryBuilder
    TurnContext --> QueryBuilder
    QueryBuilder --> RetrievalService --> RetrievedEvidence

    ActiveClaims --> Verifier
    RetrievedEvidence --> Verifier
    Verifier --> OrderCheck
    OrderCheck --> Contradiction
    OrderCheck --> Corroboration
    OrderCheck --> GeneralKnowledge
    OrderCheck --> Insufficient

    Contradiction & Corroboration & GeneralKnowledge & Insufficient --> DimensionScorer
    DimensionScorer --> TechAcc & ImplDepth & ArchClarity & EdgeCases
    DimensionScorer --> ReportSynth --> EnhancedResult

    EnhancedResult --> RouteCheck
    RouteCheck -->|Yes & Follow-ups < Max| ProbeFollowUp
    RouteCheck -->|No or Follow-up Limit Reached| NextTopic
```

### 6.1 Evaluation Domain Models and Contracts (`backend/app/evaluation/models.py`)
All evaluation data structures are strictly typed using Pydantic v2:
- `ClaimCategory`: Classification of assertions (`architecture`, `implementation`, `configuration`, `dependency`, `performance`, `general_concept`).
- `ExtractedClaim`: Atomic technical assertion extracted from the answer with confidence score and extracted terms.
- `ClaimVerdict`: Four-verdict taxonomy:
  - `CORROBORATED`: Supported by explicit retrieved repository code.
  - `CONTRADICTED`: Directly refuted by repository code.
  - `UNVERIFIED_INSUFFICIENT_EVIDENCE`: Repository evidence neither confirms nor contradicts the claim. **Crucially, missing evidence is never treated as a contradiction.**
  - `GENERAL_KNOWLEDGE`: Recognized as general computer science or software engineering knowledge not specific to the repository.
- `EvidenceCitation`: Ground-truth reference capturing `file_path`, `start_line`, `end_line`, and `snippet`. Citations are strictly constructed from actual retrieved chunks; zero citations are fabricated when retrieval returns empty context.
- `ClaimVerification`: Verification outcome for a claim, including verdict, reasoning, and supporting citations.
- `DiscrepancyReport`: Actionable report generated when a claim is contradicted, including claimed assertion, codebase reality, severity, citations, and human-readable explanation.
- `EvaluationDimensions`: Standardized 1–5 scoring across 4 dimensions: Technical Accuracy, Implementation Depth, Architectural Clarity, and Edge Case Awareness.
- `EnhancedEvaluationResult`: Unified evaluation model that encapsulates claims, verifications, discrepancies, and dimensions, while maintaining complete backward compatibility with Phase 3's `AnswerEvaluationResult` fields (`feedback`, `correctness`, `strengths`, `weaknesses`, `suggested_improvements`, `should_follow_up`).

### 6.2 Fact-Checking Evaluator (`FactCheckingEvaluator`)
The evaluator executes a deterministic, 5-stage verification sequence:
1. **Empty Retrieval Safeguard:** If no context chunks are supplied, claims asserting general concepts are marked `GENERAL_KNOWLEDGE`, while repository-specific claims are safely marked `UNVERIFIED_INSUFFICIENT_EVIDENCE`. Zero discrepancies or fabricated citations are emitted.
2. **Contradiction Detection:** Checks for explicit architectural contradictions against verified codebase facts (e.g., claiming MongoDB when the codebase uses SQLite/SQLAlchemy, or Flask when using FastAPI).
3. **Corroborating Evidence Matching:** Searches retrieved chunks for matching symbols, functions, classes, and keyword patterns. When corroborating evidence is found, creates an `EvidenceCitation` preserving exact file path and line numbers.
4. **General Knowledge Classification:** Identifies standard algorithms, design patterns, and engineering principles that do not require codebase corroboration.
5. **Insufficient Evidence Fallback:** If a claim cannot be verified or contradicted, it is marked `UNVERIFIED_INSUFFICIENT_EVIDENCE`.

### 6.3 Evaluation Pipeline (`EvaluationPipeline`)
`EvaluationPipeline` (`backend/app/evaluation/pipeline.py`) coordinates between retrieval and evaluation:
- Generates targeted search queries combining extracted candidate assertions, topic terms, and the current question.
- Invokes `RetrievalService.search_context` with strict repository isolation (`repo_id`).
- Normalizes search results into lightweight `ContextChunkRef` objects.
- Passes retrieved evidence into `FactCheckingEvaluator.evaluate`.

### 6.4 LangGraph Integration & Adaptive Follow-Up Probing
The evaluation pipeline integrates directly with LangGraph:
- **`node_evaluate_answer`:** Evaluates the candidate answer via `EvaluationPipeline` (or falls back to `BaseInterviewEngine`). Updates `InterviewState["latest_evaluation"]` and the corresponding turn in `InterviewState["turns"]`.
- **Adaptive Question Generation:** When an answer triggers follow-up probing, `node_generate_question` receives `previous_evaluation` containing discrepancy reports and formulates a targeted probe referencing the candidate's exact contradiction and the actual codebase behavior.
- **Progression Routing (`route_progression`):** Follow-up probing is triggered only when:
  - An explicit contradiction is detected (`len(discrepancies) > 0` or verdict `CONTRADICTED`), OR
  - Technical accuracy is severely lacking (`score < 3.0`).
  - **Insufficient evidence safeguard:** When repository evidence is absent, `technical_accuracy` defaults to 3.5, guaranteeing that missing evidence alone never triggers an unnecessary follow-up probe.
- **Budget Guards:** Follow-up probes increment `follow_up_count` and are strictly bounded by `max_follow_ups` (default: 2 per topic) and `max_turns` overall, preventing infinite probing loops.

---

## 7. Proposed Technology Stack

> **Note:** The components listed below represent the confirmed architectural direction. Decisions marked with *(Proposed)* will be validated during early implementation phases.

| Layer | Technology | Rationale | Status |
|---|---|---|---|
| **Backend API** | **FastAPI (Python 3.11+)** | High performance, native asynchronous support, clean integration with Python AI libraries, automatic OpenAPI docs. | *Confirmed* |
| **Workflow Engine** | **LangGraph / LangChain** | State machine with first-class pause/checkpoint/resume support for human-in-the-loop multi-turn chat. | *Confirmed* |
| **Graph Checkpointer** | **SQLite-backed Checkpointer** | Persists LangGraph graph state across HTTP turns and server restarts. (Verify exact checkpointer package API during implementation). | *Confirmed* |
| **Vector Store** | **ChromaDB (Local / Embedded)** | Zero external cloud dependency for local dev; accessed via a minimal `VectorStore` abstraction for future swappability. Sole store for v1. | *Confirmed* |
| **Code Parsing** | **Custom AST (Python, JS/TS) + Fallback Chunker** | Syntax-aware structural chunking for Python and JS/TS; extensible fallback text chunker for unsupported file types. | *Confirmed* |
| **Embeddings & LLM** | **OpenAI / Anthropic / Google Gemini (Pluggable)** | Abstracted behind a common client interface configurable via environment variables. | *Proposed* |
| **Application Session DB** | **SQLite (via SQLAlchemy / SQLModel)** | Lightweight local database for session metadata, audit logs, and final reports. | *Proposed* |
| **Web Frontend** | **React + Vite + Tailwind CSS** | Lightweight, responsive chat and report UI. *Scheduled for development in Phase 6 after backend interview flow is verified.* | *Confirmed* |

---

## 8. Benchmark-Based Evaluation Strategy

To ensure objective grading, reliable fact-checking, and protection against evaluation hallucination, GrillMe uses a **manually verified benchmark approach**. Evaluation assesses retrieval quality and answer grading rigor—not merely whether the code runs without crashes:

1. **Curated Reference Repositories:** A small collection of well-understood, public open-source repositories representing Python and JavaScript/TypeScript architectures.
2. **Known Ground-Truth Code Locations:** For each benchmark repository, key architectural decisions and components (e.g., authentication handlers, database models, error middlewares) are mapped to explicit file paths and line ranges.
3. **Expected Chunk Retrieval Set:** Pre-computed lists of code chunks that RAG must retrieve for specific benchmark queries, enabling automated computation of Recall@k and Mean Reciprocal Rank (MRR).
4. **Paired Candidate Answers:** For each interview question in the benchmark:
   - *Exemplary Answer:* Accurate, deep explanation with correct trade-offs.
   - *Partially Correct Answer:* Vague or missing edge case considerations.
   - *Hallucinated / Contradictory Answer:* Fabricates non-existent libraries or contradicts the actual code.
5. **Fixed Multi-Dimensional Rubric:** Standardized scoring across:
   - Technical Accuracy (1–5)
   - Implementation Depth (1–5)
   - Architectural Clarity (1–5)
   - Edge Case Awareness (1–5)
6. **Human-Reviewed Reference Scores:** Baseline scores established by human review to calibrate and verify that LLM evaluators consistently score answers without grading drift.

---

## 9. Important Design Decisions & Trade-Offs

### 1. Static RAG vs. Dynamic Container Execution
- **Decision:** Use static repository analysis and RAG rather than executing candidate code in sandboxed containers.
- **Trade-off:** Static analysis cannot verify runtime performance or dynamic test passes. However, executing arbitrary candidate code introduces severe security risks and complex environment dependencies. Static analysis is safe, fast, and fully sufficient for interviewing candidates on design rationale.

### 2. Initial Language Focus (Python & JS/TS) with Extensible Fallback
- **Decision:** Implement dedicated syntax-aware chunkers only for Python and JS/TS in v1, paired with an extensible fallback chunker for other files.
- **Trade-off:** Other languages will receive basic sliding-window text chunking in v1. However, focusing on the two most common web/backend languages ensures high chunk quality early without sprawling into maintaining dozens of AST parsers.

### 3. ChromaDB as Sole Local Vector Store via Abstraction
- **Decision:** Use ChromaDB exclusively for v1, accessed strictly through a clean `VectorStore` abstraction interface.
- **Trade-off:** Avoids premature multi-store implementation and configuration complexity in v1, while ensuring that substituting another store in the future requires only implementing the interface.

### 4. SQLite Checkpointing vs. In-Memory Checkpointing (`MemorySaver`)
- **Decision:** Use an SQLite-backed checkpointer as the primary local persistence mechanism for LangGraph, reserving `MemorySaver` only for isolated test experiments.
- **Trade-off:** Requires verifying package compatibility and managing an SQLite file, but guarantees that in-progress interviews survive backend server restarts or process recycles.

---

## 10. Security and Privacy Considerations

1. **Public Repositories Only:** Restricting v1 strictly to public repositories avoids handling OAuth tokens or private intellectual property.
2. **Untrusted Input Treatment:** All repository content (code, comments, `README.md`) and candidate answers are treated strictly as **untrusted input**. System prompts wrap evidence in explicit delimiter tags (`<repo_evidence>...</repo_evidence>`) to neutralize prompt injection attempts.
3. **Zero Code Execution:** The system parses code as text and syntax trees; it never compiles, runs, or executes ingested code or test scripts.
4. **Temporary Workspace Isolation & Cleanup:** Cloned repositories are isolated in temporary directories and purged after indexing or session termination.
5. **Repository Size & File Limits:** Strict size and file count caps protect against Denial of Service (DoS) attacks from massive repositories.
