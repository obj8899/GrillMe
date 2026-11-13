# GrillMe — AI Mock Interviewer for Your Own GitHub Projects

GrillMe is an AI-powered mock technical interviewer that analyzes a candidate's public GitHub repository, builds a repository-grounded knowledge base using RAG, and conducts an adaptive, evidence-based technical interview orchestrated by LangGraph.

---

## Current Status: Phase 5 — Report Synthesis, Explanations & Retry Questions Completed

- **Phase 0 (Foundation & Environment):** Completed and verified.
- **Phase 1 (Repository Ingestion & Code Parsing):** Completed and verified.
  - Safe GitHub archive retrieval with Zip Slip defense.
  - File filtering (vendor, lockfile, cache, binary, and size exclusions).
  - Syntax-aware structural parsing for **Python** (AST) and **JavaScript/TypeScript** (Tree-sitter).
  - Fallback sliding-window text chunker for documentation and unsupported languages.
  - FastAPI `/api/ingest` endpoint operational.
- **Phase 2 (RAG & ChromaDB Vector Storage):** Completed and verified.
  - Provider-independent `VectorStore` interface and `BaseEmbeddingProvider` abstraction.
  - Local, persistent **ChromaDB** store with cosine metric and multi-tenant repository isolation (`data/chroma`).
  - Local ONNX dense embeddings (`all-MiniLM-L6-v2`, 384 dimensions) running on CPU with zero external API keys.
  - Deterministic SHA-256 chunk ID hashing ensuring idempotent indexing without duplicate chunks.
  - Semantic code search with repository scoping, language filtering, distance-to-similarity conversion, and exact citations.
  - FastAPI endpoints operational: `POST /api/rag/index`, `POST /api/rag/search`, `GET /api/rag/status`, `DELETE /api/rag/repository`.
  - Empirical evaluation benchmark (`benchmarks/retrieval_benchmark.py`) achieving 100% Recall@1 and MRR 1.0000.
- **Phase 3 (LangGraph State Machine & SQLite Checkpointer):** Completed and verified.
  - Stateful pause/interrupt/resume workflow governed by LangGraph.
  - SQLite checkpointer (`data/checkpoints/interviews.sqlite`) preserving session state across process restarts.
  - Modular node architecture (`node_retrieve_context`, `node_generate_question`, `node_await_answer`, `node_evaluate_answer`, `node_finalize_report`).
  - FastAPI `/api/interviews/*` endpoints for creation, turn answers, session inspection, and cancellation.
- **Phase 4 (Evidence-Based Answer Evaluation & Adaptive Probing):** Completed and verified.
  - 4-verdict claim taxonomy: `CORROBORATED`, `CONTRADICTED`, `UNVERIFIED_INSUFFICIENT_EVIDENCE`, `GENERAL_KNOWLEDGE`.
  - Standardized 1–5 scoring across Technical Accuracy, Implementation Depth, Architectural Clarity, and Edge Case Awareness.
  - Ground-truth file and line range `EvidenceCitation` extraction; zero citation fabrication on missing evidence.
  - Adaptive follow-up probing targeting detected discrepancies while bounded by `max_follow_ups` and `max_turns`.
- **Phase 5 (Report Synthesis, Explanations & Retry Questions):** Completed and verified.
  - `ComprehensiveReport` model aggregating overall score (0–10), performance band (`exceptional`, `strong`, `adequate`, `needs_improvement`), dimensional summaries, topic performance (flagging weak topics `< 7.0`), evidence highlights, discrepancy explanations, actionable retry practice questions, and turn scorecards.
  - Backward compatibility adapter for Phase 3 `FinalReportResult` (`average_score`, `summary`, `recommendations`).
  - Deterministic report synthesizer (`DeterministicReportSynthesizer`) with prompt delimiter escaping.
  - GitHub Flavored Markdown exporter (`export_report_to_markdown`).
  - LangGraph terminal node integration (`node_finalize_report`) with SQLite checkpointer persistence.
  - Report retrieval REST API (`GET /api/interviews/{interview_id}/report`) serving both JSON and GFM Markdown.
- **Phase 6 (Web Frontend & Chat Interface):** Next pending phase (React + Vite + Tailwind CSS). Text-based interview interface; voice and video are out of scope.

---

## Project Structure

```
D:\grillme\
├── .env.example              # Environment variables template
├── .gitignore                # Git exclusions (caches, virtual env, secrets, evaluation corpora)
├── pyproject.toml            # Modern Python packaging configuration (PEP 518/621)
├── requirements.txt          # Production backend dependencies
├── requirements-dev.txt      # Development, linting, and testing dependencies
├── README.md                 # Project documentation & onboarding guide
├── AGENTS.md                 # Operational guidelines for AI coding agents
├── ARCHITECTURE.md           # System architecture, data flow & component design
├── DECISIONS.md              # Architecture Decision Records (ADRs)
├── EXPERIMENT_LOG.md         # Empirical RAG & ML evaluation registry
├── IDEA.md                   # Problem statement, scope & user journey
├── LEARNING_LOG.md           # Developer & student engineering journal
├── ROADMAP.md                # Phase-by-phase development plan
├── backend/                  # FastAPI backend application package
│   ├── __init__.py
│   └── app/
│       ├── __init__.py
│       ├── main.py           # FastAPI app instance, CORS middleware & routes
│       ├── core/
│       │   ├── __init__.py
│       │   └── config.py     # Pydantic Settings configuration & limits
│       ├── api/
│       │   ├── __init__.py
│       │   └── routes/
│       │       ├── __init__.py
│       │       ├── health.py     # Health check route (/health & /api/health)
│       │       ├── ingestion.py  # Repository ingestion endpoint (/api/ingest)
│       │       ├── interview.py  # Interview lifecycle & report endpoints (/api/interviews/*)
│       │       └── rag.py        # RAG endpoints (/api/rag/*)
│       ├── evaluation/           # Phase 4 evidence-based fact-checking & scoring
│       │   ├── __init__.py
│       │   ├── models.py         # ClaimVerdict, EvidenceCitation, DiscrepancyReport, EvaluationDimensions
│       │   ├── prompts.py        # Untrusted text delimiters & prompt builders
│       │   ├── evaluator.py      # FactCheckingEvaluator & MockEvaluator
│       │   └── pipeline.py       # EvaluationPipeline (targeted RAG verification)
│       ├── ingestion/            # Ingestion & parsing pipeline
│       │   ├── __init__.py
│       │   ├── models.py         # Ingestion models, CodeChunk schema & exceptions
│       │   ├── github_client.py  # URL validation, GitHub API metadata & zip extraction
│       │   ├── file_filter.py    # Exclusion rules, binary detection & language tags
│       │   ├── pipeline.py       # Pipeline coordinator (fetch -> filter -> parse)
│       │   └── parsers/          # Extensible parser suite
│       │       ├── __init__.py   # ParserRegistry
│       │       ├── base.py       # BaseCodeParser & ChunkContext
│       │       ├── python_parser.py # Python AST parser (functions, classes, methods)
│       │       ├── js_ts_parser.py  # JS/TS Tree-sitter parser
│       │       └── fallback_text.py # Sliding-window text chunker
│       ├── interview/            # LangGraph interview orchestration & checkpointer
│       │   ├── __init__.py
│       │   ├── checkpointer.py   # SQLiteSaver checkpointer lifecycle & thread config
│       │   ├── dependencies.py   # FastAPI dependency providers
│       │   ├── exceptions.py     # InterviewError, InterviewNotFoundError, etc.
│       │   ├── graph.py          # StateGraph compilation & interrupt/resume wiring
│       │   ├── models.py         # Request/response schemas (CreateInterviewRequest, etc.)
│       │   ├── state.py          # InterviewState schema & factory
│       │   ├── engine/           # Engine abstraction & mock implementation
│       │   │   ├── __init__.py
│       │   │   ├── base.py       # BaseInterviewEngine
│       │   │   ├── mock.py       # Deterministic MockInterviewEngine
│       │   │   └── models.py     # GeneratedQuestion, AnswerEvaluationResult, FinalReportResult
│       │   ├── nodes/            # LangGraph modular nodes
│       │   │   ├── __init__.py
│       │   │   ├── answer.py     # Candidate answer interrupt node
│       │   │   ├── context.py    # RAG context retrieval node
│       │   │   ├── evaluation.py # Answer evaluation node (wired to EvaluationPipeline)
│       │   │   ├── finalization.py # Final report compilation node (wired to synthesizer)
│       │   │   ├── progression.py # Routing & follow-up progression rules
│       │   │   └── question.py   # Adaptive question formulation node
│       │   └── services/         # Orchestration service layer
│       │       ├── __init__.py
│       │       └── interview_service.py # High-level interview session & report coordinator
│       ├── rag/                  # RAG & ChromaDB subsystem
│       │   ├── __init__.py
│       │   ├── models.py         # SearchRequest, SearchResponse, QueryResult, IndexRequest
│       │   ├── exceptions.py     # RAGError, RepositoryNotIndexedError, EmptyQueryError
│       │   ├── dependencies.py   # FastAPI dependency injection helpers
│       │   ├── embeddings/       # Embedding provider abstraction
│       │   │   ├── __init__.py
│       │   │   ├── base.py       # BaseEmbeddingProvider
│       │   │   ├── local.py      # LocalEmbeddingProvider (ONNX all-MiniLM-L6-v2)
│       │   │   └── mock.py       # MockEmbeddingProvider (fast deterministic testing)
│       │   ├── vector_store/     # Storage abstraction & implementations
│       │   │   ├── __init__.py
│       │   │   ├── base.py       # VectorStore & VectorRecord
│       │   │   ├── id_generator.py # Deterministic SHA-256 chunk ID hashing
│       │   │   └── chroma_store.py # Persistent ChromaDB vector store
│       │   └── services/         # Application orchestration services
│       │       ├── __init__.py
│       │       ├── indexing_service.py  # Chunk vectorization & upsert
│       │       └── retrieval_service.py # Repository-scoped semantic search
│       └── reporting/            # Phase 5 post-interview report synthesis
│           ├── __init__.py
│           ├── models.py         # ComprehensiveReport, TopicPerformance, EvidenceHighlight, TurnScorecard
│           ├── prompts.py        # Untrusted text escaping & report prompt foundations
│           ├── synthesizer.py    # DeterministicReportSynthesizer & MockReportSynthesizer
│           └── markdown_exporter.py # GitHub Flavored Markdown (GFM) exporter
├── benchmarks/                   # RAG evaluation benchmarks
│   └── retrieval_benchmark.py    # Recall@k and MRR benchmark runner
└── tests/                        # Automated test suite (263 tests passed across 24 modules)
    ├── __init__.py
    ├── conftest.py               # TestClient fixtures
    ├── test_health.py            # Health and root endpoint tests
    ├── test_url_validation.py    # GitHub URL validation tests
    ├── test_file_filter.py       # File exclusion, binary, and size filtering tests
    ├── test_parsers.py           # Python, JS/TS, and fallback chunker tests
    ├── test_safe_extraction.py   # Zip Slip and archive limit tests
    ├── test_ingestion_api.py     # /api/ingest endpoint integration tests
    ├── test_live_smoke.py        # Opt-in live GitHub integration test (pytest -m live)
    ├── test_rag_embeddings.py    # Mock and ONNX embedding provider tests
    ├── test_rag_vector_store.py  # Chroma CRUD, deterministic IDs & isolation tests
    ├── test_rag_services.py      # IndexingService and RetrievalService tests
    ├── test_rag_api.py           # /api/rag/* endpoint tests
    ├── test_interview_state.py   # InterviewState & SQLite persistence reconstruction tests
    ├── test_interview_nodes.py   # Engine, context retrieval, rubric & follow-up tests
    ├── test_interview_api.py     # /api/interviews/* REST API integration tests
    ├── test_evaluation_contracts.py # Phase 4 evaluation domain models & schemas
    ├── test_evaluation_prompts.py   # Phase 4 evaluation prompt builder tests
    ├── test_evaluation_fact_checker.py # Phase 4 FactCheckingEvaluator & 5-stage verification
    ├── test_evaluation_pipeline.py  # Phase 4 EvaluationPipeline & targeted RAG tests
    ├── test_interview_adaptive_probing.py # Phase 4 adaptive probing & follow-up tests
    ├── test_reporting_contracts.py  # Phase 5 reporting models & backward compatibility
    ├── test_reporting_prompts.py    # Phase 5 report prompts & untrusted text sanitization
    ├── test_reporting_synthesizer.py # Phase 5 DeterministicReportSynthesizer tests
    ├── test_reporting_markdown_exporter.py # Phase 5 GitHub Flavored Markdown exporter tests
    ├── test_reporting_finalization.py # Phase 5 LangGraph finalization node integration tests
    └── test_reporting_api.py        # Phase 5 /api/interviews/{id}/report API tests
```

---

## How Repository Ingestion Works

1. **URL Validation & Normalization:** Validates that the input is a valid public GitHub URL (e.g. `https://github.com/owner/repo`). Extracts `owner` and `repo` while rejecting malformed paths, traversal attempts, or unsupported hosts.
2. **Metadata Verification:** Queries the GitHub REST API (`/repos/{owner}/{repo}`) to verify repository existence, public accessibility, default branch, stars, and non-empty status.
3. **Safe Archive Retrieval:** Downloads a compressed zipball of the repository at its default branch via a streaming client, strictly enforcing archive size limits.
4. **Sandboxed Extraction:** Extracts the archive in an isolated temporary directory with built-in **Zip Slip defense** (rejecting relative path escapes, absolute paths, or invalid symbols) and automatic cleanup upon exit.
5. **Noise Filtering:** Inspects every file path against exclusion rules: vendor directories (`node_modules/`, `venv/`), lockfiles, caches, minified assets, and binary formats. Probes file headers for null bytes.
6. **Syntax-Aware Parsing & Chunking:** Passes selected files to the parser registry:
   - Python files are parsed using Python's native `ast` to extract classes, functions, and methods with 1-based line ranges and decorators.
   - JavaScript/TypeScript files are parsed via **Tree-sitter** (`tree-sitter-javascript`, `tree-sitter-typescript`) into semantic function, class, and export blocks.
   - Documentation and unsupported file types are chunked deterministically using the **Fallback Text Chunker** (sliding line window with configurable overlap).
7. **Chunk Model Generation:** Produces normalized `CodeChunk` objects containing repository citations, relative file paths, line ranges, symbols, and language tags.

---

## Supported Initial Languages

| Language | Extensions | Parser Engine | Extracted Units |
|---|---|---|---|
| **Python** | `.py`, `.pyi` | Python `ast` | Functions, Async Functions, Classes, Methods, Module blocks |
| **JavaScript** | `.js`, `.jsx`, `.mjs`, `.cjs` | Tree-sitter | Function declarations, Classes, Arrow functions, Exports |
| **TypeScript** | `.ts`, `.tsx`, `.mts`, `.cts` | Tree-sitter | Typed functions, Classes, TSX components, Exports |
| **Documentation** | `.md`, `.markdown`, `.rst`, `.txt`, `README` | Fallback Chunker | Line-bounded text chunks (50-line window, 10-line overlap) |
| **Configs / Others** | `.json`, `.toml`, `.yaml`, `.sql`, `.go`, etc. | Fallback Chunker | Line-bounded text chunks |

---

## File Filtering & Safety Exclusions

Files are excluded from ingestion if they match any of the following criteria:
- **Excluded Directories:** `.git/`, `.github/`, `node_modules/`, `.venv/`, `venv/`, `env/`, `__pycache__/`, `dist/`, `build/`, `.pytest_cache/`, `.mypy_cache/`, `htmlcov/`, `.idea/`, `.vscode/`, `vendor/`, etc.
- **Lockfiles & Minified Assets:** `package-lock.json`, `yarn.lock`, `poetry.lock`, `pnpm-lock.yaml`, `Cargo.lock`, `go.sum`, `*.min.js`, `*.min.css`.
- **Binary & Media Formats:** `.png`, `.jpg`, `.pdf`, `.zip`, `.exe`, `.so`, `.dll`, `.pyc`, `.whl`, `.db`, `.sqlite`, `.woff2`, `.mp4`, etc.
- **Content Inspection:** Files containing binary null bytes (`\x00`) in their initial header or failing UTF-8 decoding.
- **Size Safeguards:** Files larger than `MAX_FILE_SIZE_BYTES` (default: 100 KB) or empty files (0 bytes).

---

## Chunk Metadata Schema

Every generated `CodeChunk` contains:
```json
{
  "repo_owner": "torvalds",
  "repo_name": "linux",
  "repo_url": "https://github.com/torvalds/linux",
  "branch_or_commit": "master",
  "file_path": "kernel/sched/core.c",
  "language": "c",
  "content": "... exact source code lines ...",
  "chunk_index": 0,
  "start_line": 45,
  "end_line": 95,
  "symbol_name": "schedule",
  "chunk_type": "function"
}
```

---

## Ingestion API Usage

### Endpoint: `POST /api/ingest`

#### Example Request:
```bash
curl -X POST http://127.0.0.1:8000/api/ingest \
  -H "Content-Type: application/json" \
  -d '{"repo_url": "https://github.com/fastapi/fastapi"}'
```

#### Example Response:
```json
{
  "status": "success",
  "repository": {
    "owner": "fastapi",
    "name": "fastapi",
    "full_name": "fastapi/fastapi",
    "url": "https://github.com/fastapi/fastapi",
    "default_branch": "master",
    "description": "FastAPI framework, high performance, easy to learn, fast to code, ready for production",
    "stars": 78000,
    "commit_sha": null
  },
  "files_discovered": 142,
  "files_selected": 98,
  "files_skipped": 44,
  "chunks_produced": 412,
  "warnings": [],
  "duration_ms": 1240.5
}
```

#### Error Status Codes:
- `400 Bad Request`: Malformed or unsupported URL.
- `404 Not Found`: Repository not found on GitHub or private.
- `413 Content Too Large`: Repository archive or file count exceeds safety limits.
- `422 Unprocessable Content`: Repository is empty or has no eligible source files.
- `429 Too Many Requests`: GitHub API unauthenticated rate limit reached.

---

## RAG & Vector Retrieval API Usage

### 1. Ingest and Index a Repository (`POST /api/rag/index`)
Ingests the repository archive, generates AST chunks, and stores dense vector embeddings in ChromaDB:
```bash
curl -X POST http://127.0.0.1:8000/api/rag/index \
  -H "Content-Type: application/json" \
  -d '{"repo_url": "https://github.com/fastapi/fastapi", "force_reindex": false}'
```

Response:
```json
{
  "repo_id": "fastapi/fastapi",
  "status": "success",
  "chunks_indexed": 412,
  "chunks_skipped": 0,
  "duration_ms": 1420.5
}
```

### 2. Semantic Code Search (`POST /api/rag/search`)
Query indexed code chunks scoped strictly to the target repository:
```bash
curl -X POST http://127.0.0.1:8000/api/rag/search \
  -H "Content-Type: application/json" \
  -d '{
    "repo_id": "fastapi/fastapi",
    "query": "how is dependency injection handled?",
    "top_k": 3,
    "language": "python"
  }'
```

Response:
```json
{
  "repo_id": "fastapi/fastapi",
  "query": "how is dependency injection handled?",
  "total_results": 3,
  "results": [
    {
      "chunk_id": "fastapi/fastapi:fastapi/params.py:class:Depends:12:a1b2c3d4e5f67890",
      "repo_id": "fastapi/fastapi",
      "file_path": "fastapi/params.py",
      "language": "python",
      "chunk_type": "class",
      "symbol_name": "Depends",
      "start_line": 12,
      "end_line": 45,
      "content": "class Depends: ...",
      "distance": 0.312,
      "score": 0.844,
      "metadata": { ... }
    }
  ],
  "duration_ms": 18.2
}
```

### 3. Repository Index Status (`GET /api/rag/status`)
```bash
curl -X GET "http://127.0.0.1:8000/api/rag/status?repo_id=fastapi/fastapi"
```

Response:
```json
{
  "repo_id": "fastapi/fastapi",
  "is_indexed": true,
  "total_chunks": 412,
  "languages": ["python"]
}
```

### 4. Delete Repository Index (`DELETE /api/rag/repository`)
```bash
curl -X DELETE "http://127.0.0.1:8000/api/rag/repository?repo_id=fastapi/fastapi"
```

---

## Technical Interview API Usage (`/api/interviews/*`)

The interview state machine is governed by LangGraph and backed by persistent SQLite checkpoints.

### 1. Create and Start Interview (`POST /api/interviews`)
Initializes the LangGraph state machine, verifies repository indexing, retrieves initial codebase context, and generates the first question:
```bash
curl -X POST http://127.0.0.1:8000/api/interviews \
  -H "Content-Type: application/json" \
  -d '{
    "repo_id": "fastapi/fastapi",
    "max_turns": 3,
    "max_follow_ups": 1,
    "candidate_id": "candidate_jane",
    "initial_topic": "Dependency Injection"
  }'
```

Response (`201 Created`):
```json
{
  "interview_id": "int_9a8b7c6d5e4f",
  "repo_id": "fastapi/fastapi",
  "status": "waiting_for_answer",
  "current_turn": 0,
  "max_turns": 3,
  "total_turns": 3,
  "current_topic": "Dependency Injection",
  "current_question": "In `fastapi/params.py`, examine `Depends`. Explain its core responsibility, architectural trade-offs, and how it integrates with the rest of 'fastapi/fastapi'.",
  "turns": [],
  "latest_evaluation": null,
  "final_report": null,
  "overall_score": null,
  "created_at": "2026-11-06T10:00:00Z",
  "updated_at": "2026-11-06T10:00:00Z"
}
```

### 2. Inspect Active Interview State (`GET /api/interviews/{interview_id}`)
Fetches the current progress, current question, turn history, and completed report:
```bash
curl -X GET http://127.0.0.1:8000/api/interviews/int_9a8b7c6d5e4f
```

### 3. Submit Candidate Answer (`POST /api/interviews/{interview_id}/answer`)
Resumes the LangGraph thread, scores the answer across technical accuracy, codebase grounding, and reasoning depth, then advances to a follow-up, next question, or final report:
```bash
curl -X POST http://127.0.0.1:8000/api/interviews/int_9a8b7c6d5e4f/answer \
  -H "Content-Type: application/json" \
  -d '{
    "answer": "Depends in fastapi/params.py encapsulates dependency sub-graphs, ensuring shared state resolution and clean lifecycle management across endpoint calls."
  }'
```

Response (`200 OK`):
```json
{
  "interview_id": "int_9a8b7c6d5e4f",
  "repo_id": "fastapi/fastapi",
  "status": "waiting_for_answer",
  "current_turn": 1,
  "max_turns": 3,
  "total_turns": 3,
  "current_topic": "Data Models & State Management",
  "current_question": "In `fastapi/routing.py`, examine how APIRoute compiles request handlers...",
  "turns": [
    {
      "turn_index": 0,
      "topic": "Dependency Injection",
      "question": "In `fastapi/params.py`, examine `Depends`...",
      "candidate_answer": "Depends in fastapi/params.py...",
      "score": 8.5,
      "feedback": "Solid explanation showing good familiarity with repository architecture.",
      "is_follow_up": false
    }
  ],
  "latest_evaluation": {
    "technical_accuracy": 8.5,
    "codebase_grounding": 8.5,
    "reasoning_and_depth": 8.0,
    "overall_score": 8.5,
    "correctness": true,
    "should_follow_up": false
  },
  "final_report": null,
  "overall_score": null,
  "created_at": "2026-11-06T10:00:00Z",
  "updated_at": "2026-11-06T10:01:30Z"
}
```

### 4. Cancel Interview (`POST /api/interviews/{interview_id}/cancel`)
Marks the interview as cancelled and prevents further answer submissions:
```bash
curl -X POST http://127.0.0.1:8000/api/interviews/int_9a8b7c6d5e4f/cancel
```

### 5. Reconnect / Resume (`POST /api/interviews/{interview_id}/resume`)
Allows a disconnected candidate or UI to recover the active session without submitting an empty answer:
```bash
curl -X POST http://127.0.0.1:8000/api/interviews/int_9a8b7c6d5e4f/resume
```

### 6. Retrieve Final Performance Report (`GET /api/interviews/{interview_id}/report`)
Fetches the synthesized post-interview performance report for a completed session. Supports both structured JSON (default) and formatted GitHub Flavored Markdown (GFM).

#### A. JSON Format (`?format=json` or default)
```bash
curl -X GET "http://127.0.0.1:8000/api/interviews/int_9a8b7c6d5e4f/report" \
  -H "Accept: application/json"
```

Response (`200 OK`):
```json
{
  "interview_id": "int_9a8b7c6d5e4f",
  "candidate_id": "candidate_jane",
  "repository": {
    "repo_id": "fastapi/fastapi",
    "owner": "fastapi",
    "name": "fastapi"
  },
  "overall_score": 8.5,
  "performance_band": "strong",
  "dimensional_breakdown": {
    "technical_accuracy": {
      "dimension": "technical_accuracy",
      "average_score": 4.25,
      "evaluations_count": 3,
      "feedback_summary": "Demonstrated solid technical accuracy across turns."
    },
    "implementation_depth": {
      "dimension": "implementation_depth",
      "average_score": 4.0,
      "evaluations_count": 3,
      "feedback_summary": "Good implementation depth with clear code awareness."
    },
    "architectural_clarity": {
      "dimension": "architectural_clarity",
      "average_score": 4.5,
      "evaluations_count": 3,
      "feedback_summary": "Clear grasp of architectural design patterns."
    },
    "edge_case_awareness": {
      "dimension": "edge_case_awareness",
      "average_score": 3.75,
      "evaluations_count": 3,
      "feedback_summary": "Identified key edge cases with minor omissions."
    }
  },
  "topic_breakdowns": [
    {
      "topic": "Dependency Injection",
      "average_score": 8.5,
      "turns_count": 1,
      "strengths": ["Clear understanding of Depends in fastapi/params.py"],
      "weaknesses": [],
      "is_weak": false
    }
  ],
  "weak_topics": [],
  "evidence_highlights": [
    {
      "turn_index": 0,
      "topic": "Dependency Injection",
      "claim_quote": "Depends encapsulates dependency sub-graphs in fastapi/params.py",
      "citations": [
        {
          "file_path": "fastapi/params.py",
          "start_line": 12,
          "end_line": 45,
          "snippet": "class Depends: ..."
        }
      ],
      "context": "Corroborated by codebase evidence"
    }
  ],
  "discrepancy_explanations": [],
  "retry_questions": [],
  "turn_scorecards": [
    {
      "turn_index": 0,
      "topic": "Dependency Injection",
      "question": "In fastapi/params.py, examine Depends...",
      "candidate_answer": "Depends in fastapi/params.py...",
      "score": 8.5,
      "dimension_scores": {
        "technical_accuracy": 4.25,
        "implementation_depth": 4.0,
        "architectural_clarity": 4.5,
        "edge_case_awareness": 3.75
      },
      "verdict_summary": "1 claim corroborated, 0 discrepancies"
    }
  ],
  "average_score": 8.5,
  "summary": "Completed interview with strong overall performance (score: 8.5/10.0).",
  "recommendations": ["Continue reviewing edge cases in concurrent request handling."],
  "generated_at": "2026-11-06T10:05:00Z"
}
```

#### B. Markdown Format (`?format=markdown`)
```bash
curl -X GET "http://127.0.0.1:8000/api/interviews/int_9a8b7c6d5e4f/report?format=markdown"
```

Response (`200 OK`, `Content-Type: text/markdown; charset=utf-8`):
```markdown
# Technical Interview Performance Report

- **Candidate ID:** candidate_jane
- **Repository:** fastapi/fastapi
- **Generated At:** 2026-11-06T10:05:00Z
- **Performance Band:** Strong
- **Overall Score:** 8.5 / 10.0

## Executive Summary
Completed interview with strong overall performance across 3 turns.

## Dimensional Breakdown
| Dimension | Score (1-5) | Summary |
|---|---|---|
| Technical Accuracy | 4.25 | Demonstrated solid technical accuracy across turns. |
| Implementation Depth | 4.00 | Good implementation depth with clear code awareness. |
| Architectural Clarity | 4.50 | Clear grasp of architectural design patterns. |
| Edge Case Awareness | 3.75 | Identified key edge cases with minor omissions. |

## Topic Performance
| Topic | Turns | Score (0-10) | Status |
|---|---|---|---|
| Dependency Injection | 1 | 8.5 | Proficient |

## Evidence Highlights
- **Turn 0 (Dependency Injection):** *"Depends encapsulates dependency sub-graphs in fastapi/params.py"*
  - Ground truth: `fastapi/params.py:12-45`
...
```

#### Error Status Codes:
- `404 Not Found`: If `interview_id` does not exist in the checkpointer.
- `409 Conflict`: If the interview is still in progress (`created`, `in_progress`, `waiting_for_answer`) or was cancelled.
- `422 Unprocessable Entity`: If `format` is not `json` or `markdown`.

---

## Interview Lifecycle & Persistence Architecture

- **Human-in-the-Loop Interrupts:** LangGraph pauses execution inside `await_answer` with status `"waiting_for_answer"`. The server processes other requests with zero CPU overhead.
- **SQLite Checkpointing:** Graph state is persisted to `data/checkpoints/interviews.sqlite` under thread ID `interview_id`. The interview survives server restarts and crashes.
- **Strict Idempotency:** Answers can only be submitted when an interview is in `waiting_for_answer` status at the `await_answer` interrupt boundary. Completed and cancelled sessions reject new answers with `409 Conflict`.
- **Evidence-Based Evaluation (Phase 4):** Evaluates candidate claims against retrieved code evidence using a 4-verdict taxonomy (`CORROBORATED`, `CONTRADICTED`, `UNVERIFIED_INSUFFICIENT_EVIDENCE`, `GENERAL_KNOWLEDGE`) and fixed multi-dimensional rubrics (1–5 scale). Triggers targeted adaptive follow-up probing when contradictions or severe inaccuracies occur.
- **Report Synthesis (Phase 5):** Aggregates cumulative turn scores, normalized dimensional ratings, weak topic identification (`score < 7.0`), evidence highlights, discrepancy explanations, and actionable retry practice questions into a unified `ComprehensiveReport` available via API in JSON and GFM Markdown.
- **Persistence Architecture:** Reports and session states are stored atomically in `data/checkpoints/interviews.sqlite` without requiring a separate relational database. In-flight and completed sessions are safely recoverable, with an automated reconstruction fallback if report re-derivation is needed.

---

## Configurable Limits (`.env`)

Configure safety thresholds and RAG settings in `.env` (copied from `.env.example`):

```ini
# Maximum repository archive download size in bytes (default: 50 MB)
MAX_REPO_SIZE_BYTES=52428800

# Maximum eligible files processed per repository (default: 500)
MAX_FILE_COUNT=500

# Maximum size per individual file in bytes (default: 100 KB)
MAX_FILE_SIZE_BYTES=102400

# Line window and overlap for fallback text chunker
CHUNK_SIZE_LINES=50
CHUNK_OVERLAP_LINES=10

# RAG & ChromaDB Configuration
CHROMA_PERSIST_DIRECTORY=data/chroma
CHROMA_COLLECTION_NAME=grillme_code_chunks
EMBEDDING_MODEL_NAME=all-MiniLM-L6-v2
EMBEDDING_DIMENSION=384
EMBEDDING_BATCH_SIZE=64
RETRIEVAL_DEFAULT_TOP_K=5

# Optional GitHub Personal Access Token (raises rate limits from 60/hr to 5,000/hr)
# GITHUB_TOKEN=ghp_your_token_here
```

---

## Known Limitations (v1 Scope)

- **Public Repositories Only:** Private repositories requiring OAuth are not supported in v1.
- **Zero Code Execution:** GrillMe never executes, builds, or tests repository code.
- **Initial First-Class Structural Parsing:** Python and JavaScript/TypeScript have AST/Tree-sitter structural parsing. Other languages (Go, Rust, Java, C++) use the fallback text chunker in v1.

---

## Local Setup & Development Guide (Windows 11 / PowerShell)

### 1. Virtual Environment & Dependencies
```powershell
# Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install all production and development dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-dev.txt
```

### 2. Run Automated Unit & Integration Tests
```powershell
# Run the complete test suite (263 tests passed across 24 modules)
pytest

# Optional: Run the live GitHub integration test (requires active internet access)
pytest -m live
```

### 3. Run the RAG Evaluation Benchmark
```powershell
# Run the grounded codebase retrieval benchmark
python benchmarks/retrieval_benchmark.py
```

### 4. Code Quality & Typing Checks
```powershell
# Run Ruff linter
ruff check .

# Run Mypy strict type checker
mypy backend tests benchmarks
```

### 5. Start the FastAPI Development Server
```powershell
uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```
Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) to explore and test the endpoints interactively.
