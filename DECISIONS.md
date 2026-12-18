# GrillMe — Architecture Decision Records (ADRs)

This document tracks significant architectural and technical decisions made for **GrillMe**. Each record captures the context, chosen direction, status, and associated trade-offs.

---

## ADR Template for Future Decisions

When adding a new architectural decision, copy the template below and assign the next sequential ID:

```markdown
### ADR-XXX: [Short, descriptive title]

- **Status:** Proposed | Accepted | Deprecated | Superseded
- **Date:** YYYY-MM-DD
- **Author(s):** [Name / Agent]

#### Context & Problem Statement
What is the problem being addressed? What constraints or requirements motivate this decision?

#### Considered Options
1. Option A: ...
2. Option B: ...

#### Decision & Rationale
What was chosen and why? How does it satisfy the project goals?

#### Consequences & Trade-offs
- **Positive:** Benefits gained.
- **Negative / Risks:** Trade-offs, limitations, or additional complexity introduced.
- **Mitigation:** How negative consequences will be handled.
```

---

## Active & Proposed Decisions

### ADR-001: Adoption of Retrieval-Augmented Generation (RAG) for Codebase Grounding

- **Status:** Proposed
- **Date:** 2026-11-03
- **Author(s):** Core Team

#### Context & Problem Statement
To conduct an effective interview on a developer's repository, the AI interviewer needs precise awareness of the code, architecture, and configuration. While modern LLMs have growing context windows, stuffing an entire multi-thousand-line repository into a prompt on every turn is cost-prohibitive, introduces high latency, and degrades reasoning precision (the "needle-in-a-haystack" problem).

#### Considered Options
1. **Full-Context Ingestion:** Paste the entire repository text into the prompt context for every turn.
2. **Abstract-Only Profiling:** Generate a high-level summary at ingestion and rely solely on the summary without referring back to code.
3. **Retrieval-Augmented Generation (RAG):** Index chunked repository files and dynamically retrieve relevant classes, functions, and configs based on the conversation turn and candidate claims.

#### Decision & Rationale
Adopt **Retrieval-Augmented Generation (RAG)** using structural/syntax-aware chunking combined with hybrid (dense vector + sparse keyword) retrieval. RAG allows GrillMe to ground questions and fact-check candidate claims against exact file locations and code snippets while keeping token consumption and latency manageable.

#### Consequences & Trade-offs
- **Positive:** Scales to medium and large codebases; keeps token costs low; enables precise fact-checking by providing exact file and line references.
- **Negative / Risks:** Code chunking is harder than plain text chunking; poor chunking can sever dependencies and destroy context; requires embedding and vector store infrastructure.
- **Mitigation:** Use structural chunking (preserving class/function boundaries) and hybrid search (BM25 + embeddings) to preserve precision.

---

### ADR-002: Using LangGraph for Interview Orchestration

- **Status:** Proposed
- **Date:** 2026-11-03
- **Author(s):** Core Team

#### Context & Problem Statement
A technical interview is not a simple question-and-answer loop. It requires structured pacing: an initial greeting and system overview, followed by deep dives into selected modules, adaptive follow-up probing when answers are weak or contradictory, and a final debrief with scoring. An unstructured single-prompt chatbot cannot reliably enforce this flow without losing track of interview progress.

#### Considered Options
1. **Unstructured Prompt Chaining:** Single multi-turn LLM chat thread relying on system prompt instructions to manage pacing.
2. **Hardcoded Procedural Script (Python state loop):** Pure Python code managing state transitions with LLM calls embedded as plain functions.
3. **LangGraph State Graph:** A stateful, graph-based workflow engine providing cyclic transitions, state checkpointing, and conditional routing.

#### Decision & Rationale
Adopt **LangGraph** for orchestrating the interview workflow. LangGraph provides explicit state schemas, checkpointing, cyclic graphs (essential for retry/probing loops), and conditional routing based on candidate answer evaluations.

#### Consequences & Trade-offs
- **Positive:** Deterministic control over interview stages; clear separation of nodes (question generation, fact-checking, scoring, report generation); built-in state persistence.
- **Negative / Risks:** Adds a framework dependency; requires learning curve for graph schemas and state management.
- **Mitigation:** Keep the state schema clean, typed, and well-documented with minimal node complexity.

---

### ADR-003: Public GitHub Repositories Only for Initial Scope (v1)

- **Status:** Proposed
- **Date:** 2026-11-03
- **Author(s):** Core Team

#### Context & Problem Statement
Supporting private repositories requires GitHub OAuth app registration, handling user credentials, managing sensitive token lifecycles, and assuming legal/security risks for private source code.

#### Considered Options
1. **Full GitHub OAuth & Private Repo Access in v1:** Request user permissions and read private repositories immediately.
2. **Public GitHub Repositories First:** Support only publicly accessible repositories in v1, deferring OAuth and private repo access to a subsequent release.

#### Decision & Rationale
Limit version 1 strictly to **public GitHub repositories**. Anyone can test and use the application without authentication setup, eliminating credential storage vulnerabilities and simplifying early development.

#### Consequences & Trade-offs
- **Positive:** Zero credential handling overhead; low security attack surface; faster path to a working prototype.
- **Negative / Risks:** Users with closed-source or private portfolio projects cannot test them without making them public.
- **Mitigation:** Design the ingestion interface as an abstract fetcher so a future authenticated private repository fetcher can be dropped in cleanly.

---

### ADR-004: Modular Separation of Concerns

- **Status:** Proposed
- **Date:** 2026-11-03
- **Author(s):** Core Team

#### Context & Problem Statement
Building an AI system where API routing, ingestion, vector search, orchestration, and evaluation are intertwined makes testing, debugging, and iterative learning difficult.

#### Considered Options
1. **Monolithic Script / Flat Architecture:** Implement everything in a few large backend scripts.
2. **Decoupled Modular Architecture:** Separate functional domains into independent packages: `ingestion`, `rag`, `orchestrator`, `evaluation`, `reporting`, and `api`.

#### Decision & Rationale
Enforce a **strictly decoupled modular architecture**. Each package has a single responsibility, well-defined typed interfaces, and independent unit tests.

#### Consequences & Trade-offs
- **Positive:** Easy to unit-test components in isolation; clean mental model for students and new contributors; components can be upgraded without breaking others.
- **Negative / Risks:** Slightly more boilerplate and interface definition work up front.
- **Mitigation:** Maintain clear type definitions and docstrings in each module.

---

### ADR-005: Static Code Analysis vs. Dynamic Runtime Execution

- **Status:** Proposed
- **Date:** 2026-11-03
- **Author(s):** Core Team

#### Context & Problem Statement
An interviewer could theoretically evaluate a candidate's project by running its test suite, building containers, or profiling live performance. However, executing arbitrary user code poses major security and infrastructure challenges.

#### Considered Options
1. **Dynamic Sandbox Execution:** Build and run repository code in secure Docker containers to verify test suites and runtime metrics.
2. **Static Code Analysis & RAG:** Inspect code files, configuration, tests, and documentation purely through static parsing and text retrieval without executing the code.

#### Decision & Rationale
Adopt **Static Code Analysis & RAG** for v1. GrillMe's core mission is to interview the human candidate on their design rationale, architecture, and edge cases, not to act as a CI runner. Static analysis is safe, fast, inexpensive, and eliminates the risk of running untrusted code.

#### Consequences & Trade-offs
- **Positive:** No container isolation risks; no complex environment setup (missing databases, secrets, external APIs); instant analysis.
- **Negative / Risks:** Cannot verify runtime performance, benchmarks, or if the code actually compiles/runs cleanly.
- **Mitigation:** The AI interviewer can specifically ask the candidate about build steps, testing strategies, and runtime performance during the interview.

---

### ADR-006: ChromaDB as Sole Initial Local Vector Store via Abstraction

- **Status:** Accepted
- **Date:** 2026-11-03 (Accepted: 2026-11-06)
- **Author(s):** Core Team

#### Context & Problem Statement
Vector retrieval requires an indexing and search engine. Supporting multiple vector database backends during early development adds maintenance overhead and configuration bloat, while cloud-hosted options (Pinecone, Weaviate Cloud) require external accounts and API keys.

#### Considered Options
1. **Cloud Vector Service (e.g., Pinecone):** High scalability but requires network access and external API credentials.
2. **Multiple Vector Databases in v1 (ChromaDB + Qdrant):** Premature multi-store complexity before core interview flows are verified.
3. **ChromaDB Exclusively for v1 behind a Minimal Abstraction:** An embedded vector database running locally in-process, accessed strictly through a minimal `VectorStore` interface.

#### Decision & Rationale
Adopt **ChromaDB as the sole initial local vector store for v1**, accessed strictly via a clean, minimal `VectorStore` abstraction interface. ChromaDB runs embedded locally with zero external cloud accounts. Defining a clean abstraction prevents vendor lock-in and allows dropping in alternative stores in future versions without rewriting retrieval or orchestration logic. Do not implement Qdrant or other vector store implementations in v1.

#### Consequences & Trade-offs
- **Positive:** Zero external setup; runs completely offline/locally; zero cloud costs; clean interface boundaries for future extension.
- **Negative / Risks:** Limited multi-tenant scaling on massive indexes compared to dedicated distributed clusters.
- **Mitigation:** The `VectorStore` interface guarantees that switching to a production-grade store later requires only a single new adapter class.

---

### ADR-007: SQLite-Backed Persistence for LangGraph State Checkpointing

- **Status:** Proposed
- **Date:** 2026-11-03
- **Author(s):** Core Team

#### Context & Problem Statement
LangGraph orchestrates multi-turn technical interviews where the graph must pause after generating a question, await candidate input over HTTP, and resume execution. If the backend process recycles or restarts between turns, in-memory state is permanently lost, stranding the interview.

#### Considered Options
1. **In-Memory Checkpointing (`MemorySaver`):** Simple and built-in, but state vanishes on server restart or process recycle.
2. **SQLite-Backed Checkpointing:** Lightweight, persistent local file storage that preserves graph execution checkpoints across server restarts with zero external infrastructure.
3. **External Distributed Database (e.g., PostgreSQL / Redis):** Robust for high concurrency but introduces external infrastructure overhead and local setup friction for students and developers.

#### Decision & Rationale
Adopt **SQLite-backed persistence as the primary checkpointer** for LangGraph graph state in local development.
- SQLite checkpoints persist graph state across HTTP turns and server restarts.
- Reserve `MemorySaver` solely for small, isolated unit test experiments.
- **Implementation Caveat:** The implementation must use the appropriate LangGraph checkpointer package and API for the installed version (e.g., verify whether the installed version provides `SqliteSaver` in `langgraph.checkpoint.sqlite` or a companion package, rather than assuming an API name without verification during implementation).
- **Separation of Concerns:** LangGraph graph checkpoints and relational application session data (e.g., user profiles, session metadata, transcripts, final report records) have distinct responsibilities and schemas, even though SQLite is used for both.

#### Consequences & Trade-offs
- **Positive:** In-progress interviews survive process recycles and restarts; zero cloud dependencies; clean state resumption.
- **Negative / Risks:** Potential SQLite write locking under high concurrent load; requires checking exact package/API names during Phase 3 implementation.
- **Mitigation:** Concurrency is low for single-user local development; package imports will be tested and verified directly during Phase 3 setup.

---

### ADR-008: Local ONNX Embeddings (`all-MiniLM-L6-v2`) and Deterministic Chunk ID Hashing

- **Status:** Accepted
- **Date:** 2026-11-06
- **Author(s):** Antigravity AI & Core Team

#### Context & Problem Statement
Generating dense vector embeddings for RAG retrieval typically requires either external API keys (OpenAI, Voyage, Cohere) or large local PyTorch models (>1 GB) that complicate installation on student machines and fail offline. Furthermore, repeated ingestion runs of the same repository can create duplicate vector entries if chunk IDs are randomized (e.g. UUIDv4).

#### Considered Options
1. **Cloud Embeddings API (e.g. OpenAI text-embedding-3-small):** High quality, but requires network connectivity, paid API tokens, and risks breaking offline development.
2. **Local PyTorch / Sentence-Transformers:** High quality, but downloads massive PyTorch wheels (>1 GB) and has high RAM overhead.
3. **Local ONNX all-MiniLM-L6-v2 via ChromaDB + Deterministic Hashing:** Lightweight (~80 MB), CPU-optimized inference with zero external network calls, coupled with deterministic SHA-256 chunk IDs for idempotent indexing and a fast unit-testing `MockEmbeddingProvider`.

#### Decision & Rationale
Adopt **local ONNX-based all-MiniLM-L6-v2** as the primary embedding model, abstracted behind `BaseEmbeddingProvider`. Assign chunk IDs deterministically via `f"{repo_id}:{file_path}:{chunk_type}:{symbol}:{start_line}:{content_hash[:16]}"`. Use `MockEmbeddingProvider` for offline unit tests to achieve sub-second test execution without touching ONNX or downloading models.

#### Consequences & Trade-offs
- **Positive:** 100% offline and free; zero API keys required; 384-dimensional vectors keep Chroma storage light; idempotent upsert prevents duplicate vectors.
- **Negative / Risks:** 384 dimensions have lower capacity than larger models (e.g. 1536-dim text-embedding-3-large), but benchmark Recall@1 achieved 100% on codebase queries.
- **Mitigation:** Prepending file path and symbol names to the embedded text ensures precise lexical-semantic alignment. Alternative embedding providers can be plugged into `BaseEmbeddingProvider` at any time.

---

### ADR-009: Interview Engine Abstraction (`BaseInterviewEngine`), Mock Provider, and Deferred LLM API Integration

- **Status:** Accepted
- **Date:** 2026-11-06
- **Author(s):** Antigravity AI & Core Team

#### Context & Problem Statement
The LangGraph interview state machine requires logic to generate questions grounded in repository code, score candidate answers against multi-dimensional rubrics (0–10 scale), and compile structured reports. During local development, automated testing, and CI/CD pipelines, external paid LLM credentials (e.g., OpenAI, Anthropic, Gemini) are not always available or desirable, and network latency could make automated tests flaky.

#### Considered Options
1. **Direct Cloud LLM Client Integration in Phase 3:** Hardcode OpenAI/Anthropic/Gemini SDK calls into the nodes. Fails without active paid API keys and makes tests slow and non-deterministic.
2. **Procedural In-Line Heuristics:** Hardcode static question templates directly in node functions. Limits extensibility and tightly couples graph execution to a single mock implementation.
3. **Engine Abstraction Layer (`BaseInterviewEngine`) with Deterministic `MockInterviewEngine`:** Define structured Pydantic contracts (`GeneratedQuestion`, `AnswerEvaluationResult`, `FinalReportResult`) on an abstract base class. Provide `MockInterviewEngine` as a deterministic, offline implementation for development and testing, deferring external LLM provider adapters to Phase 4 / Phase 5.

#### Decision & Rationale
Adopt **Option 3: `BaseInterviewEngine` abstraction with a deterministic `MockInterviewEngine`**.
- Graph nodes (`node_generate_question`, `node_evaluate_answer`, `node_finalize_report`) depend strictly on `BaseInterviewEngine`.
- `MockInterviewEngine` deterministically extracts symbol names and file paths from retrieved chunks, avoids duplicate questions, scores answers on a 0–10 scale across technical accuracy, codebase grounding, and reasoning depth, and enforces `max_follow_ups`.
- Production LLM providers can be implemented as interchangeable adapters conforming to `BaseInterviewEngine` without altering graph structure or state management.

#### Consequences & Trade-offs
- **Positive:** 100% offline development and sub-second test execution; zero external dependencies or API keys required for Phase 3; structured Pydantic schemas enforce type-safety across engine boundaries.
- **Negative / Risks:** Mock engine responses rely on heuristic keyword/symbol matching rather than nuanced semantic understanding.
- **Mitigation:** Comprehensive test coverage verifies both grounded context responses and empty-retrieval fallbacks. The engine contract matches the prompt interface required for real LLMs in Phase 4.

---

### ADR-010: Evidence-Based Fact-Checking Architecture, Claim Verdict Taxonomy, Citation Provenance, and Adaptive Probing

- **Status:** Accepted
- **Date:** 2026-11-06
- **Author(s):** Antigravity AI & Core Team

#### Context & Problem Statement
Evaluating candidate responses during technical interviews requires objective verification against codebase reality. Naive single-prompt LLM evaluation suffers from hallucination, conflates missing retrieval evidence with candidate falsehoods, fabricates non-existent file paths and line ranges, and risks unbounded follow-up loops. To maintain architectural integrity and candidate trust, GrillMe requires a robust fact-checking evaluator that grounds claims in actual repository evidence without hallucination.

#### Considered Options
1. **Monolithic Single-Prompt LLM Evaluation:** Submit candidate answers, retrieved chunks, and scoring rubrics directly to an LLM in a single pass. High risk of hallucinated citations, conflating absence of evidence with factual contradictions, and non-deterministic scoring drift.
2. **Strict Binary AST / Regex Verifier:** Parse candidate claims into programmatic assertions and query the AST. Highly brittle, fails on conceptual explanations, design rationale, or high-level architecture trade-offs.
3. **Decomposed Multi-Stage Fact-Checking Architecture:** Separate claim extraction, targeted RAG retrieval, verdict classification across a structured 4-outcome taxonomy, strict citation provenance, multi-dimensional scoring (1–5 scale), and budget-bounded adaptive follow-up probing.

#### Decision & Rationale
Adopt **Option 3: Decomposed Multi-Stage Fact-Checking Architecture**.
- **Structured Verdict Taxonomy:** Classify assertions into `CORROBORATED`, `CONTRADICTED`, `UNVERIFIED_INSUFFICIENT_EVIDENCE`, and `GENERAL_KNOWLEDGE`.
- **Missing Evidence is NOT Contradiction:** When repository evidence is absent or incomplete, claims are classified as `UNVERIFIED_INSUFFICIENT_EVIDENCE`. Absence of evidence is never equated with contradiction.
- **Strict Citation Provenance:** `EvidenceCitation` records require genuine file provenance (`file_path`, `start_line`, `end_line`, and `snippet`). Citations are strictly constructed from actual retrieved chunks; zero citations or discrepancies are fabricated on empty retrieval.
- **Decoupled Evaluation Pipeline:** `EvaluationPipeline` connects the Phase 2 `RetrievalService` with the `FactCheckingEvaluator`, enforcing repository isolation (`repo_id`) and isolating retrieval logic from verification logic.
- **Backward Compatibility:** `EnhancedEvaluationResult` preserves all legacy fields of `AnswerEvaluationResult` (`feedback`, `correctness`, `strengths`, `weaknesses`, `suggested_improvements`, `should_follow_up`), preventing breaking changes across existing API routes or session serialization.
- **Adaptive Probing with Budget Guards:** Follow-up probes are triggered only by explicit contradictions or severe inaccuracies (`technical_accuracy.score < 3.0`). When evidence is unverified, `technical_accuracy.score` defaults to 3.5 to prevent unnecessary follow-up probing. All follow-ups are strictly capped by `max_follow_ups` per topic and `max_turns` overall.
- **Offline Deterministic Testing:** Provide `FactCheckingEvaluator` and `MockEvaluator` implementations allowing full test suite execution in under 1 second without external paid LLM credentials.

#### Consequences & Trade-offs
- **Positive:** Zero hallucination of evidence or file paths; clear separation between candidate falsehoods and unindexed code; deterministic testing; resilient against prompt injection via `<candidate_answer>` and `<repo_evidence>` delimiters; clean compatibility with existing Phase 3 graph and API.
- **Negative / Risks:** More structured boilerplate and Pydantic schemas; deterministic heuristic evaluator relies on known contradiction patterns until external cloud LLM providers are connected.
- **Mitigation:** The `BaseEvaluator` abstraction ensures that cloud LLM providers (OpenAI, Anthropic, Gemini) can be connected seamlessly without modifying graph nodes, pipeline contracts, or state schemas.

---

### ADR-011: Report Synthesis Architecture, Deterministic Aggregation, SQLite Checkpoint Persistence, and Multi-Format Exporters

- **Status:** Accepted
- **Date:** 2026-11-06
- **Author(s):** Antigravity AI & Core Team

#### Context & Problem Statement
At the conclusion of a technical interview, multi-turn evaluation data, fact-checking verdicts, code citations, and qualitative notes must be compiled into a clear, actionable performance report. Relying on an unstructured, single-prompt LLM call to synthesize the entire report introduces hallucination risks (inventing scores that contradict turn evaluations, dropping legitimate code citations, or hallucinating repository paths). Furthermore, introducing a separate relational database table or ORM for reports in Phase 5 creates dual-write consistency risks and unnecessary operational overhead for local developer environments.

#### Considered Options
1. **Monolithic LLM Report Synthesis Prompt:** Feed all turns and evaluations into an LLM and ask for a free-form report. High risk of mathematical inconsistency, score hallucination, lost citations, and prompt injection from candidate text.
2. **Dedicated Relational Database (SQLAlchemy / SQLModel):** Maintain a separate relational database for interview session metadata and reports alongside the LangGraph checkpointer. Introduces duplicate persistence layers, dual-write synchronization complexity, and schema migration overhead.
3. **Deterministic Report Synthesizer with Unified SQLite Checkpoint Persistence:** Aggregate multi-turn scores and rubrics deterministically using typed Pydantic models (`ComprehensiveReport`), store the report atomically in `InterviewState["summary_report"]` within the LangGraph SQLite checkpointer (`data/checkpoints/interviews.sqlite`), and export via dedicated JSON and GitHub Flavored Markdown exporters.

#### Decision & Rationale
Adopt **Option 3: Deterministic Report Synthesizer with Unified SQLite Checkpoint Persistence**.
- **Deterministic Aggregation (`DeterministicReportSynthesizer`):** Calculates overall score (0–10 scale) as the exact arithmetic mean of turn scores; maps to `PerformanceBand` (`exceptional`, `strong`, `adequate`, `needs_improvement`); normalizes dimensional averages (1–5 scale); and identifies weak topics strictly using the `< 7.0` threshold.
- **Evidence Highlights & Discrepancies:** Resolves positive highlights exclusively from `CORROBORATED` claims with verified file provenance (filtering out unverified or empty citations). Synthesizes discrepancy explanations exclusively from `CONTRADICTED` claims.
- **Actionable Retry Questions:** Generates targeted practice questions referencing specific repository files and weaknesses to help candidates improve.
- **Unified SQLite Persistence:** Stores the serialized `ComprehensiveReport` directly within `InterviewState["summary_report"]` in `interviews.sqlite`. No separate database or ORM table is created. An automated reconstruction fallback re-derives the report on-the-fly if `summary_report` is omitted in completed sessions.
- **Backward Compatibility:** Injects legacy fields (`average_score`, `summary`, `recommendations`) to ensure Phase 3 `FinalReportResult` consumers remain 100% operational without breaking changes.
- **Multi-Format REST API:** Serves finalized reports via `GET /api/interviews/{interview_id}/report` in both structured JSON (`application/json`) and styled GitHub Flavored Markdown (`text/markdown`).

#### Consequences & Trade-offs
- **Positive:** Zero scoring hallucination; mathematical consistency guaranteed; exact citation provenance preserved; lightweight single-file persistence in SQLite; clean separation of concerns; support for both machine-readable JSON and human-readable Markdown.
- **Negative / Risks:** Complex cross-session analytics queries (e.g. "average score across 1,000 candidates") require inspecting SQLite checkpoint blobs rather than issuing relational SQL queries.
- **Mitigation:** For local single-developer mock interviewing (v1), the unified checkpointer persistence is ideal and robust. When multi-tenant cross-session analytics are required in future phases, a dedicated analytics database or export pipeline can be added without altering the synthesizer contract.

---

### ADR-012: V1 Evaluation Architecture Freeze & AI Reliability Controls

- **Status:** Accepted
- **Date:** 2026-12-17
- **Author(s):** Antigravity AI & Core Team

#### Context & Problem Statement
Controlled live benchmarking against Gemini 2.5 Flash (`Phase 8D.3C`, 42 ONNX cases, `max_retries=0`) showed strong semantic reasoning on structurally valid responses (`19/21 = 90.5%` valid-only tier agreement; `32/42 = 76.2%` selective simulated tier agreement vs `30/42 = 71.4%` deterministic), alongside `17` upstream HTTP `503` failures, `1` HTTP `429`, `1` `15s` timeout, and `2` Pydantic `schema_validation_error` rejections (`H26`, `H40`) whose field diagnostics were lost during exception sanitization.

#### Decision & Rationale
Freeze V1 official scoring on **`EvaluationMode.DETERMINISTIC`** while retaining `EvaluationMode.SHADOW` strictly for non-interfering diagnostics (see [docs/evaluation_architecture.md](docs/evaluation_architecture.md)). Reject `EVALUATION_MODE=hybrid` safely back to `DETERMINISTIC` until future Phase 8E+ authorization.

Harden provider reliability across all Gemini calls:
1. Shared wall-clock deadlines, `Retry-After` respect, permanent-quota fail-fast, and capped per-subsystem retry budgets (`RepositoryUnderstandingAgent` max 4 HTTP attempts, `ConversationalQuestionGenerator` max 3 total HTTP attempts preventing nested `4 x 2` multiplication, `GeminiSemanticJudge` max 2 HTTP attempts).
2. Sanitized field-level `ValidationDiagnosticItem` reporting (never persisting raw input payloads or secrets).
3. Thread-safe `ProviderAvailabilityGuard` suppressing repeated optional shadow requests during upstream outages without interrupting deterministic evaluation or question generation.
