# GrillMe — Development Roadmap

This roadmap breaks down the construction of GrillMe from absolute zero into small, disciplined, and sequential phases. Every phase defines a concrete objective, specific implementation tasks, verifiable deliverables, and rigorous verification criteria.

> **Status Notice:** Phases 0 through 5 are completed and verified. Implementation of Phase 6 (Web Frontend & Interactive Chat Interface) is next pending.

---

## Workstream Overview

```
[Phase 0: Foundation & Environment (Checkpoints 0.1 - 0.6)] ──► COMPLETED
               │
               ▼
[Phase 1: Ingestion & Parsing (Python, JS/TS + Fallback)]  ──► COMPLETED
               │
               ▼
[Phase 2: RAG & Indexing (ChromaDB via Abstraction)]       ──► COMPLETED
               │
               ▼
[Phase 3: LangGraph Orchestrator (SQLite Pause/Resume Checkpoints)] ──► COMPLETED
               │
               ▼
[Phase 4: Answer Evaluation & Fact-Checking]               ──► COMPLETED
               │
               ▼
[Phase 5: Report Synthesis, Explanations & Retry Questions] ──► COMPLETED
               │
               ▼
[Phase 6: Web Frontend & Chat Interface (React + Vite)]
               │
               ▼
[Phase 7: End-to-End Integration & Local Deployment]

============================================================
Continuous Workstream: Evaluation, Benchmarking & Experiments
============================================================
```

---

## Phase 0: Project Foundation & Development Environment Setup

- **Status:** *Completed*
- **Objective:** Establish the repository structure, version control linkage, isolated Python virtual environment, dependency management, baseline testing harness, Git hygiene rules, and developer documentation.

### Checkpoint 0.1: Project Structure Review & Finalization
- **Status:** *Completed*
- **Task:** Review and finalize the proposed directory layout (`backend/app/{api,core}`, `tests/`, configuration and documentation files).
- **Deliverables:** Documented and agreed directory structure reflecting the decoupled modular architecture.
- **Verification Criteria:** Clean layout specification adhering to ADR-004 with no circular dependencies. Verified.

### Checkpoint 0.2: GitHub Repository Initialization & Local Linkage
- **Status:** *Completed*
- **Task:** Initialize the Git repository locally, configure tracking to the remote GitHub repository (`https://github.com/obj8899/GrillMe`), verify `.gitignore` excludes virtual environments, IDE files, environment secrets, temporary cloned repos, and protects raw/processed corpus or benchmark evaluation data from accidental Git inclusion.
- **Deliverables:** Git repository initialized and connected to the GitHub remote repository with clean working tree.
- **Verification Criteria:** `git status` reports clean working directory; remote repository origin is correctly configured; ignore rules cover data, clones, and secrets. Verified.

### Checkpoint 0.3: Python & Virtual Environment Setup
- **Status:** *Completed*
- **Task:** Verify Python 3.11+ installation (Python 3.13.5 active), create an isolated virtual environment (`.venv`), and document activation commands across operating systems.
- **Deliverables:** Active local virtual environment (`.venv`).
- **Verification Criteria:** `python --version` outputs Python 3.11 or higher within the activated virtual environment. Verified (Python 3.13.5).

### Checkpoint 0.4: Minimal Backend Package & Configuration
- **Status:** *Completed*
- **Task:** Create minimal backend package configuration (`pyproject.toml`, `requirements.txt`, `requirements-dev.txt`), define core development tools (`fastapi`, `uvicorn`, `pytest`, `ruff`, `mypy`), and add `.env.example` for environment variable templates.
- **Deliverables:** Package configuration file and environment template in project root.
- **Verification Criteria:** Package configuration parses cleanly; linter (`ruff`) and type-checker (`mypy`) execute without configuration errors. Verified.

### Checkpoint 0.5: Basic Test Harness & Sanity Verification
- **Status:** *Completed*
- **Task:** Set up `pytest` test runner harness under `tests/` and add automated health and root endpoint sanity tests.
- **Deliverables:** Executable test suite in `tests/test_health.py`.
- **Verification Criteria:** `pytest` runs and passes with 100% exit code 0. Verified (3 passed in 0.05s).

### Checkpoint 0.6: Exact Local Setup Documentation
- **Status:** *Completed*
- **Task:** Document the exact step-by-step local setup process in `README.md` (cloning, virtual environment creation, activation, dependency installation, running tests, and starting FastAPI).
- **Deliverables:** Comprehensive onboarding section in `README.md`.
- **Verification Criteria:** A developer following `README.md` from scratch can activate the environment and execute the test suite without undocumented steps. Verified.

---

## Phase 1: Repository Ingestion & Code Parsing Pipeline

- **Status:** *Completed*
- **Objective:** Build an isolated ingestion service that accepts a public GitHub URL, clones/downloads the repository safely into a temporary directory without executing code, filters non-code assets, and parses code with initial syntax-aware support for Python and JavaScript/TypeScript plus an extensible fallback sliding-window text chunker.
- **Implementation Tasks:**
  - Implement Git/GitHub archive fetcher to stream public repository archives into a sandboxed temporary directory with automatic cleanup.
  - Implement repository URL validation and size/file count safety limits.
  - Implement file exclusion filters (ignoring `.git/`, binary files, assets, `node_modules/`, `venv/`, lockfiles).
  - Implement extensible chunker base interface (`BaseCodeChunker` / `BaseCodeParser`).
  - Implement syntax-aware chunkers for **Python** (`.py`) and **JavaScript/TypeScript** (`.js`, `.jsx`, `.ts`, `.tsx`), preserving class, function, and module boundaries.
  - Implement fallback sliding-window text chunker for documentation and unsupported languages.
  - Extract high-level repository summary, chunk metadata, and parsing statistics via `/api/ingest`.
- **Expected Deliverables:**
  - Module: `backend/app/ingestion/` containing fetcher, cleaner, structural parsers, and fallback chunker.
  - Unit tests with mock repositories verifying exclusion filters, size limits, Python/TS AST chunking, and fallback behavior.
- **Verification Criteria:**
  - Running ingestion against sample Python and TypeScript repos extracts function/class chunks with accurate line ranges and metadata headers. (Verified: `test_parsers.py`).
  - Non-code files and lockfiles are completely excluded. (Verified: `test_file_filter.py`).
  - Cloned temporary directories are purged after processing. (Verified: `tempfile.TemporaryDirectory`).
  - Zero repository code is executed during ingestion. (Verified).

---

## Phase 2: RAG Pipeline & Code Knowledge Base Indexing

- **Status:** *Completed*
- **Objective:** Transform chunked code into a searchable knowledge base using ChromaDB as the sole initial local vector store behind a storage abstraction, combined with deterministic ID hashing, local dense ONNX embeddings, repository scoping, and comprehensive API endpoints.
- **Implementation Tasks:**
  - Define a clean, minimal `VectorStore` abstraction interface for adding chunks, querying similarity, and filtering metadata (`backend/app/rag/vector_store/base.py`).
  - Implement the **ChromaDB** adapter implementing the `VectorStore` interface for local/embedded development with persistent storage under `data/chroma` (`backend/app/rag/vector_store/chroma_store.py`).
  - Implement deterministic SHA-256 chunk ID assignment for idempotent re-indexing (`backend/app/rag/vector_store/id_generator.py`).
  - Implement provider-independent embedding abstraction `BaseEmbeddingProvider` with local ONNX model `all-MiniLM-L6-v2` (384 dimensions) and fast unit-test `MockEmbeddingProvider` (`backend/app/rag/embeddings/`).
  - Implement `IndexingService` with configurable batching, context-augmented chunk headers, and re-indexing idempotency (`backend/app/rag/services/indexing_service.py`).
  - Implement `RetrievalService` with query validation, repository scoping (`where={"repo_id": repo_id}`), optional language filtering, and cosine distance to normalized similarity conversion (`backend/app/rag/services/retrieval_service.py`).
  - Expose FastAPI endpoints for RAG operations: `POST /api/rag/index`, `POST /api/rag/search`, `GET /api/rag/status`, and `DELETE /api/rag/repository` (`backend/app/api/routes/rag.py`).
  - Construct a reproducible retrieval evaluation benchmark script (`benchmarks/retrieval_benchmark.py`) and log findings in `EXPERIMENT_LOG.md`.
- **Expected Deliverables:**
  - Module: `backend/app/rag/` containing `VectorStore` interface, `ChromaVectorStore`, embedding providers, indexing/retrieval services, and Pydantic models.
  - Automated test suites (`tests/test_rag_embeddings.py`, `tests/test_rag_vector_store.py`, `tests/test_rag_services.py`, `tests/test_rag_api.py`) verifying CRUD, scoping, idempotency, and API endpoints.
  - Benchmark script `benchmarks/retrieval_benchmark.py` testing retrieval metrics against real repository code.
- **Verification Criteria:**
  - Semantic queries for repository functions return the exact file and symbol in top results (Verified: 100% Recall@1, MRR 1.0000 on benchmark).
  - Multi-tenant isolation verified: chunks from repo A are never returned when querying repo B (Verified: `test_chroma_store.py` & `test_rag_services.py`).
  - Switching or mocking the `VectorStore` or `EmbeddingProvider` requires zero changes to application services (Verified: `MockEmbeddingProvider` used throughout tests).

---

## Phase 3: LangGraph Interview State Machine & Orchestrator

- **Status:** *Completed*
- **Objective:** Implement the stateful interview controller using LangGraph to govern interview stages, pacing, topic progression, and turn management, featuring SQLite-backed persistence to support pause/checkpoint/resume cycles across server restarts.
- **Implementation Tasks:**
  - Define the `InterviewState` schema (tracking session ID, thread ID, repo profile, topic list, turn index, conversation history, and evaluations). (Completed in Batch B)
  - Implement `BaseInterviewEngine` abstraction with structured Pydantic schemas and deterministic `MockInterviewEngine` for offline tests. (Completed in Batch C)
  - Implement `retrieve_context` node integrated with Phase 2 `RetrievalService` for repository-scoped context retrieval. (Completed in Batch C)
  - Implement `generate_question` node grounded in code chunks with rubric and duplicate prevention. (Completed in Batch C)
  - Configure the **SQLite-backed checkpointer** (`SqliteSaver`) to persist graph execution state across turns and process restarts. (Completed in Batch B)
  - Implement pause/interrupt boundary: persist state to SQLite checkpointer via `interrupt()` and yield control to API. (Completed in Batch B)
  - Implement resume transition: accept candidate answer from API via `Command(resume=...)`, reload state, and resume graph execution. (Completed in Batch B & C)
  - Implement `evaluate_answer` node scoring technical accuracy, codebase grounding, and reasoning on a 0–10 scale. (Completed in Batch C)
  - Implement state transition conditional edges (`route_progression`) handling follow-up probing and enforcing `max_follow_ups`. (Completed in Batch C)
  - Implement turn limit guards and wrap-up transition (`finalize_report`). (Completed in Batch C)
  - Implement FastAPI REST routes and session lifecycle under `/api/interviews` (`POST /`, `GET /{id}`, `POST /{id}/answer`, `POST /{id}/cancel`, `POST /{id}/resume`). (Completed in Batch D)
- **Expected Deliverables:**
  - Module: `backend/app/interview/` containing `state.py`, `models.py`, `exceptions.py`, `checkpointer.py`, `graph.py`, `engine/`, `nodes/`, `services/`, and `dependencies.py`.
  - Route module: `backend/app/api/routes/interview.py` with FastAPI endpoints.
  - Concrete automated pause/resume tests verifying interrupt, SQLite state persistence across process restarts, thread isolation, and follow-up enforcement (`tests/test_interview_state.py`, `tests/test_interview_nodes.py`, `tests/test_interview_api.py`).
- **Verification Criteria:**
  - **Pause/Resume Test with SQLite Checkpointer Passes:** Test explicitly verifies that the graph halts after generating a question, successfully persists checkpointed state in SQLite, reloads state when a candidate answer is delivered, and resumes execution seamlessly to evaluation. Verified.
  - State survives simulated process restart without data corruption. Verified.
  - Follow-up probing is capped at `max_follow_ups` and completes at `max_turns`. Verified.
  - REST API routes under `/api/interviews/*` pass all integration tests. Verified.

---

## Phase 4: Answer Evaluation & Evidence-Based Fact-Checking

- **Status:** *Completed*
- **Objective:** Create the evaluation and fact-checking engine that compares a candidate's verbal claims against retrieved code evidence to detect inaccuracies, hallucinations, or contradictions using a fixed grading rubric and adaptive follow-up probing.
- **Implementation Tasks:**
  - **Batch A:** Implement evaluation domain models (`ExtractedClaim`, `ClaimVerdict`, `EvidenceCitation`, `ClaimVerification`, `DiscrepancyReport`, `EvaluationDimensions`, `EnhancedEvaluationResult`) and prompt foundations with security delimiters (`backend/app/evaluation/models.py`, `backend/app/evaluation/prompts.py`).
  - **Batch B:** Implement deterministic fact-checking evaluator (`FactCheckingEvaluator`), `MockEvaluator`, and `BaseEvaluator` abstraction with 5-stage verification order, source citation preservation, and multi-dimensional scoring (`backend/app/evaluation/evaluator.py`).
  - **Batch C:** Implement targeted RAG search and `EvaluationPipeline` connecting candidate assertions to repository retrieval with strict repository scoping (`backend/app/evaluation/pipeline.py`).
  - **Batch D:** Connect `EvaluationPipeline` to LangGraph's `node_evaluate_answer` with engine fallback, and wire `node_generate_question` with adaptive follow-up probing targeted at contradicted claims, respecting `max_follow_ups` and `max_turns` (`backend/app/interview/nodes/`, `backend/app/interview/engine/mock.py`, `backend/app/interview/graph.py`, `backend/app/interview/services/interview_service.py`, `backend/app/interview/dependencies.py`).
  - **Batch E:** Conduct comprehensive verification, audit critical edge cases (missing evidence handling, citation provenance, duplicate answer prevention, follow-up budget limits), and update system documentation (`ARCHITECTURE.md`, `DECISIONS.md`, `ROADMAP.md`).
- **Expected Deliverables:**
  - Module: `backend/app/evaluation/` containing evaluator models, prompt builders, fact-checking evaluator, and evaluation pipeline.
  - Integration: Updated `backend/app/interview/` nodes and graph supporting evaluation and adaptive probing.
  - Automated test suites: `tests/test_evaluation_contracts.py` (30 tests), `tests/test_evaluation_prompts.py` (15 tests), `tests/test_evaluation_fact_checker.py` (20 tests), `tests/test_evaluation_pipeline.py` (14 tests), and `tests/test_interview_adaptive_probing.py` (9 tests).
- **Verification Criteria:**
  - Evaluator reliably flags answers claiming non-existent libraries or contradictory architecture with typed `DiscrepancyReport` and `CONTRADICTED` verdict. (Verified: `test_evaluation_fact_checker.py`).
  - Accurate explanations receive high rubric scores and extract corroborating code line citations with genuine file provenance. (Verified: `test_evaluation_fact_checker.py`).
  - Missing repository evidence is safely marked `UNVERIFIED_INSUFFICIENT_EVIDENCE` with zero fabricated citations. (Verified: `test_evaluation_fact_checker.py`).
  - Adaptive follow-up probing loops target detected discrepancies while strictly respecting `max_follow_ups` and `max_turns`. (Verified: `test_interview_adaptive_probing.py`).
  - Full test suite across repository passes (185 tests), Ruff and Mypy 100% clean. (Verified).

---

## Phase 5: Report Synthesis, Explanations & Retry Questions

- **Status:** *Completed*
- **Objective:** Aggregate multi-turn evaluation data into a structured, readable performance report containing scores, strengths, weak topics, code-grounded explanations, and actionable retry questions, accessible via REST API in both JSON and GitHub Flavored Markdown formats.
- **Implementation Tasks:**
  - **Batch A (Contracts & Prompts):** Define Pydantic v2 reporting models (`ComprehensiveReport`, `DimensionSummary`, `TopicPerformance`, `EvidenceHighlight`, `DiscrepancyExplanation`, `RetryPracticeQuestion`, `TurnScorecard`, `PerformanceBand`), ensure backward compatibility adapters for Phase 3 `FinalReportResult`, and build report prompt foundations with untrusted text delimiter escaping (`backend/app/reporting/models.py`, `backend/app/reporting/prompts.py`).
  - **Batch B (Synthesizer & Markdown Exporter):** Implement `DeterministicReportSynthesizer` for multi-turn scoring normalization, weak topic tagging (< 7.0), evidence quote resolution, discrepancy synthesis, and targeted retry question generation. Implement `export_report_to_markdown` for GitHub Flavored Markdown export. Implement `MockReportSynthesizer` for unit tests (`backend/app/reporting/synthesizer.py`, `backend/app/reporting/markdown_exporter.py`).
  - **Batch C (Finalization & Report API):** Wire report synthesizer into LangGraph terminal node (`node_finalize_report`), register synthesizer dependency injection (`get_report_synthesizer`), implement report retrieval with state reconstruction fallback in `InterviewService.get_interview_report`, and expose `GET /api/interviews/{interview_id}/report` endpoint supporting `format=json` and `format=markdown` (`backend/app/interview/nodes/finalization.py`, `backend/app/interview/graph.py`, `backend/app/interview/dependencies.py`, `backend/app/interview/services/interview_service.py`, `backend/app/api/routes/interview.py`).
  - **Batch D (Documentation & Wrap-Up):** Synchronize `ARCHITECTURE.md`, `ROADMAP.md`, and `README.md` to accurately document the reporting engine, SQLite checkpointer persistence architecture, scoring rules, report retrieval REST API, and Phase 5 verification results.
- **Expected Deliverables:**
  - Module: `backend/app/reporting/` containing models, synthesizer, markdown exporter, and prompt templates.
  - LangGraph integration in `backend/app/interview/nodes/finalization.py` and API route in `backend/app/api/routes/interview.py`.
  - Automated test suites: `tests/test_reporting_contracts.py` (30 tests), `tests/test_reporting_prompts.py` (13 tests), `tests/test_reporting_synthesizer.py` (14 tests), `tests/test_reporting_markdown_exporter.py` (5 tests), `tests/test_reporting_finalization.py` (5 tests), and `tests/test_reporting_api.py` (6 tests).
- **Verification Criteria:**
  - Final report contains all required sections (Executive Summary, Overall Score 0–10, Performance Band, Dimensional Breakdown 1–5, Topic Breakdown with weak topic badges, Evidence Highlights with code citations, Technical Discrepancies & Realities, Actionable Retry Questions, and Itemized Turn Scorecards). (Verified: `test_reporting_synthesizer.py` & `test_reporting_markdown_exporter.py`).
  - Scores are mathematically consistent with turn evaluations; weak topics strictly identified at `< 7.0` threshold. (Verified).
  - Unverified claims with missing evidence are excluded from positive highlights; only corroborated claims are highlighted. (Verified).
  - Both JSON and Markdown formats served via `GET /api/interviews/{interview_id}/report` with proper status codes (200, 404, 409, 422). (Verified: `test_reporting_api.py`).
  - Backward compatibility with Phase 3 `FinalReportResult` maintained via `average_score`, `summary`, and `recommendations` fields. (Verified: `test_reporting_contracts.py` & `test_reporting_finalization.py`).
  - Full test suite across repository passes (263 tests passed, 1 deselected), Ruff and Mypy 100% clean. (Verified).

---

## Phase 6: Web Frontend & Interactive Chat Interface

- **Status:** *Not Started*
- **Objective:** Develop a clean, responsive web user interface using React + Vite + Tailwind CSS that allows candidates to submit repositories, view ingestion status, conduct the chat interview, and review their report.
- **Implementation Note:** *Developed in Phase 6 after the core backend interview flow (Phases 1–5) is verified and operational.*
- **Implementation Tasks:**
  - Set up React + Vite + Tailwind CSS frontend application.
  - Build Repository Submission view with input validation and loading spinners.
  - Build Ingestion Progress view displaying indexing status.
  - Build Interactive Chat view with message streaming, role tags, and turn indicators.
  - Build Post-Interview Report view with scorecards, explanations, retry questions, collapsible code snippets, and download options.
  - Connect frontend to FastAPI backend endpoints.
- **Expected Deliverables:**
  - Frontend codebase in `web/` or `frontend/`.
  - Working local web interface communicating smoothly with backend APIs.
- **Verification Criteria:**
  - A user can enter a URL, wait for ingestion, answer questions in chat, and view the rendered final report entirely in the browser.
  - UI gracefully displays backend loading states and error messages (e.g., repo not found).

---

## Phase 7: End-to-End Integration, Hardening & Local Deployment

- **Status:** *Not Started*
- **Objective:** Connect all components, harden error handling, prevent prompt injection, optimize performance, and provide a single-command local run experience.
- **Implementation Tasks:**
  - End-to-end integration tests covering the complete flow from URL input to final report export.
  - Implement prompt injection mitigations treating repository code and candidate answers as untrusted text.
  - Add request rate-limiting and input sanitization.
  - Create a single CLI startup script or `docker-compose.yml` for running backend and frontend locally.
  - Update user and developer documentation with step-by-step setup guides.
- **Expected Deliverables:**
  - End-to-end integration test suite in `tests/e2e/`.
  - Local run configuration and setup scripts.
  - Comprehensive documentation in `README.md`.
- **Verification Criteria:**
  - A developer can clone GrillMe, run a single setup command, and complete a full interview session locally.
  - End-to-end automated test passes cleanly in CI/test environments.

---

## Continuous Workstream: Evaluation, Benchmarking & Experiments

- **Status:** *Not Started*
- **Objective:** Maintain an empirical, reproducible discipline for evaluating retrieval quality and answer grading rigor—not just whether the application runs—using a manually verified benchmark.
- **Implementation Tasks:**
  - **Curate Manually Verified Benchmark:** Assemble a small, curated set of public reference repositories (Python and JavaScript/TypeScript).
  - **Ground-Truth Mapping:** Document known supporting code locations (files, functions, line ranges) and expected relevant chunks for benchmark queries.
  - **Paired Answer Dataset:** Create test sets of exemplary, partially correct, and intentionally hallucinated/incorrect answers with human-reviewed reference scores.
  - **Rubric Calibration:** Calibrate the fixed multi-dimensional rubric (Technical Accuracy, Implementation Depth, Architectural Clarity, Edge Case Awareness) against human evaluations to detect scoring drift.
  - **RAG & Chunking Experiments:** Run systematic experiments comparing:
    - Python and JS/TS structural chunking vs. fallback text chunking.
    - ChromaDB dense retrieval vs. hybrid BM25 + ChromaDB.
    - Embedding models and similarity thresholds.
  - Log all hypotheses, parameters, metrics, and conclusions in `EXPERIMENT_LOG.md`.
- **Expected Deliverables:**
  - Benchmark dataset and calibration evaluation scripts in `benchmarks/`.
  - Rigorous records of empirical findings in `EXPERIMENT_LOG.md`.
- **Verification Criteria:**
  - Automated benchmark suite evaluates both retrieval quality (Recall@k, MRR) and grading consistency against human reference scores.
  - Every architectural or algorithmic change to the RAG or evaluation pipeline is backed by logged experimental data demonstrating improvement.
