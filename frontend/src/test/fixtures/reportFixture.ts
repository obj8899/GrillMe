import { ComprehensiveReport } from "@/types/report";

export const mockComprehensiveReport: ComprehensiveReport = {
  interview_id: "int_report_test_001",
  repo_id: "octocat/hello-world",
  candidate_id: "dev_candidate_42",
  created_at: "2026-11-14T10:00:00Z",
  completed_at: "2026-11-14T10:45:00Z",
  total_turns: 3,
  overall_score: 8.4,
  performance_band: "proficient",
  executive_summary:
    "Candidate demonstrated proficient architectural understanding of repository subsystems with solid grasp of isolation boundaries.",
  key_strengths: [
    "Clean separation between ingestion parsing and embedding generation",
    "Detailed knowledge of SQLite checkpointing mechanics",
  ],
  critical_growth_areas: [
    "Clarify concurrency locking patterns during vector store indexing",
  ],
  dimensional_breakdown: [
    {
      dimension_name: "technical_accuracy",
      average_score: 4.2,
      ten_scale_score: 8.4,
      top_strengths: ["Factual alignment with chunking logic"],
      common_gaps: ["Overstated ChromaDB thread safety guarantees"],
      rationale_summary: "Strong accuracy across the board with minor concurrency oversights.",
    },
    {
      dimension_name: "implementation_depth",
      average_score: 4.0,
      ten_scale_score: 8.0,
      top_strengths: ["Deep explanation of tree-sitter AST nodes"],
      common_gaps: [],
      rationale_summary: "Good mechanical knowledge of parser implementations.",
    },
  ],
  topic_breakdowns: [
    {
      topic_name: "System Design",
      turns_count: 2,
      average_score: 8.5,
      status: "proficient",
      strengths: ["Understands modular decoupling"],
      weaknesses: [],
      questions_asked: ["Explain the architectural boundaries between ingestion and RAG."],
    },
    {
      topic_name: "Concurrency",
      turns_count: 1,
      average_score: 6.5,
      status: "needs_improvement",
      strengths: [],
      weaknesses: ["Needs to review SQLite WAL mode and threading locks"],
      questions_asked: ["How does SQLiteCheckpointerManager guarantee thread safety?"],
    },
  ],
  weak_topics: ["Concurrency"],
  strong_topics: ["System Design"],
  evidence_highlights: [
    {
      claim_quote: "The ingestion module parses files without executing repository code.",
      verdict: "supported",
      file_path: "backend/app/ingestion/parsers/python_parser.py",
      start_line: 25,
      end_line: 40,
      symbol_name: "PythonAstParser",
      snippet: "def parse_code(source: str): return ast.parse(source)",
      explanation: "Corroborated by static AST parsing implementation which never imports or executes user modules.",
    },
  ],
  discrepancy_explanations: [
    {
      topic: "Concurrency",
      candidate_assertion: "The checkpointer uses an in-memory queue to serialize writes.",
      codebase_reality: "The checkpointer uses threading.Lock around sqlite3 connections rather than an in-memory queue.",
      citation: {
        file_path: "backend/app/interview/checkpointer.py",
        start_line: 85,
        end_line: 95,
        symbol_name: "SQLiteCheckpointerManager",
        snippet: "with self._lock:\n    if self._saver is None: ...",
      },
      severity: "moderate",
      conceptual_explanation: "Using mutex locking on connection initialization differs fundamentally from asynchronous write queueing.",
      remediation_advice: "Inspect SQLiteCheckpointerManager in backend/app/interview/checkpointer.py.",
    },
  ],
  retry_questions: [
    {
      question_id: "retry_1",
      topic: "Concurrency",
      target_weakness: "Locking vs queueing in SQLite checkpointer",
      prompt: "Walk through the thread synchronization model used in SQLiteCheckpointerManager.",
      difficulty: "medium",
      hint: "Review the self._lock context manager and how connection instances are cached.",
      code_reference_file: "backend/app/interview/checkpointer.py",
    },
  ],
  actionable_recommendations: [
    "Review backend/app/interview/checkpointer.py to solidify understanding of SQLite connection lifecycle under multithreaded FastAPI execution.",
  ],
  turn_scorecards: [
    {
      turn_index: 0,
      topic: "System Design",
      question: "Explain the architectural boundaries between ingestion and RAG.",
      candidate_answer_excerpt: "We decouple ingestion from vector storage using strict data models.",
      overall_score: 8.5,
      correctness: true,
      is_follow_up: false,
      key_strengths: ["Clear boundaries explained"],
      key_gaps: [],
    },
  ],
};

