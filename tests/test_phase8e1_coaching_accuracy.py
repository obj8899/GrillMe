"""Offline regression tests for Phase 8E.1 coaching accuracy & report quality."""

from __future__ import annotations

from typing import Any

from backend.app.evaluation.evaluator import (
    FactCheckingEvaluator,
    extract_deterministic_claims,
    is_conversational_filler,
)
from backend.app.evaluation.models import ClaimVerdict, EvidenceBasis
from backend.app.interview.engine.models import ContextChunkRef
from backend.app.rag.evidence_selection import select_diverse_evidence
from backend.app.reporting.markdown_exporter import export_report_to_markdown
from backend.app.reporting.synthesizer import DeterministicReportSynthesizer


class TestPhase8E1CoachingAccuracy:
    """Comprehensive Phase 8E.1 regression suite (100% offline, zero live Gemini calls)."""

    def test_generic_instruction_never_leaks_into_illustrative_answer(self) -> None:
        turns = [
            {
                "turn_index": 0,
                "topic": "System Architecture",
                "question": "How do the API and worker layers interact?",
                "candidate_answer": "The API writes jobs to Postgres and the worker reads them.",
                "is_follow_up": False,
                "rubric": {
                    "concept_id": "stage2_arch",
                    "applicable_dimensions": ["technical_accuracy", "architectural_clarity"],
                },
                "context_chunks": [],
                "evaluation": {
                    "overall_score": 6.5,
                    "correctness": True,
                    "strengths": ["Factual claims verified by codebase evidence."],
                    "weaknesses": ["Clarify component boundaries."],
                    "claims": [],
                    "verifications": [],
                },
            }
        ]
        blueprint = {
            "project_name": "DemoApp",
            "concepts": [
                {
                    "concept_id": "stage2_arch",
                    "name": "System Architecture",
                    "stage": "stage_2_system_architecture",
                    "relevant_modules": ["src/api.ts", "src/worker.ts"],
                    "expected_understanding": [
                        "Describe major system components and their separation of concerns.",
                        "Explain how components communicate and where state is persisted.",
                    ],
                }
            ],
        }

        report = DeterministicReportSynthesizer().synthesize_report(
            "int_no_instr", "org/demo", turns, blueprint=blueprint
        )
        outline = report.turn_scorecards[0].suggested_answer_outline
        assert outline is not None
        # With no verified factual snippets or factual claims, illustrative answer must be withheld
        assert outline.evidence_sufficient_for_example is False
        assert outline.illustrative_example_answer is None
        assert (
            outline.outline_note and "Insufficient repository code evidence" in outline.outline_note
        )

    def test_evidence_selection_excludes_import_stubs_when_substantive_code_exists(self) -> None:
        candidates = [
            {
                "file_path": "app/api/role/route.ts",
                "start_line": 1,
                "end_line": 3,
                "symbol_name": None,
                "content": (
                    'import { NextResponse } from "next/server";\n'
                    'import { supabase } from "@/lib/supabaseClient";'
                ),
                "chunk_type": "module",
                "score": 0.92,
            },
            {
                "file_path": "app/api/candidates/route.ts",
                "start_line": 10,
                "end_line": 35,
                "symbol_name": "GET",
                "content": (
                    "export async function GET(req: Request) {\n"
                    "  const { data } = await supabase.from('candidates').select('*');\n"
                    "  return NextResponse.json(data);\n"
                    "}"
                ),
                "chunk_type": "function",
                "score": 0.78,
            },
            {
                "file_path": "app/admin/page.tsx",
                "start_line": 15,
                "end_line": 42,
                "symbol_name": "AdminDashboard",
                "content": (
                    "export default function AdminDashboard() {\n"
                    "  const [rankings, setRankings] = useState([]);\n"
                    "  return <CandidateTable rows={rankings} />;\n"
                    "}"
                ),
                "chunk_type": "function",
                "score": 0.75,
            },
        ]
        selected = select_diverse_evidence(
            candidates,
            query_text=(
                "How do app/api/candidates/route.ts and app/admin/page.tsx interact with Supabase?"
            ),
            target_modules=["app/api/candidates/route.ts", "app/admin/page.tsx"],
            max_results=2,
        )
        selected_paths = [s["file_path"] for s in selected]
        assert "app/api/candidates/route.ts" in selected_paths
        assert "app/admin/page.tsx" in selected_paths
        assert "app/api/role/route.ts" not in selected_paths

    def test_conversational_filler_excluded_while_concise_and_mixed_claims_preserved(self) -> None:
        fillers = [
            "for this one also",
            "Let me explain",
            "As I mentioned earlier",
            "Give me a second",
            "Basically",
            "I think",
            "In my opinion",
            "Thank you",
            "Okay",
            "Coming to your question",
        ]
        for f in fillers:
            assert is_conversational_filler(f) is True, f"Expected filler: {f}"

        mixed_and_concise = [
            "I think Redis handles caching.",
            "Basically, JWT authentication protects the endpoints.",
            "In my opinion, PostgreSQL was preferable for consistency.",
            "As mentioned earlier, retries use exponential backoff.",
            "Uses SQLite.",
            "Redis caches results.",
            "Ollama runs locally.",
            "JWT expires.",
            "No retries.",
            "Async workers.",
        ]
        for valid in mixed_and_concise:
            assert is_conversational_filler(valid) is False, f"Should not filter: {valid}"
            claims = extract_deterministic_claims(valid)
            assert len(claims) >= 1, f"Expected extracted claim for: {valid}"

        # Historical checkpoint replay with stored filler claim must suppress it from roadmap
        turns = [
            {
                "turn_index": 0,
                "topic": "Local Inference",
                "question": "Why Ollama?",
                "candidate_answer": "for this one also. Ollama runs locally for privacy.",
                "evaluation": {
                    "overall_score": 8.0,
                    "correctness": True,
                    "claims": [
                        {
                            "claim_id": "c1",
                            "statement": "for this one also",
                            "category": "implementation",
                        },
                        {
                            "claim_id": "c2",
                            "statement": "Ollama runs locally for privacy.",
                            "category": "implementation",
                        },
                    ],
                    "verifications": [
                        {
                            "claim_id": "c1",
                            "verdict": "unverified_insufficient_evidence",
                            "evidence_basis": "unsupported",
                            "citations": [],
                        },
                        {
                            "claim_id": "c2",
                            "verdict": "supported",
                            "evidence_basis": "verified_implementation",
                            "citations": [
                                {
                                    "file_path": "ollama.py",
                                    "start_line": 1,
                                    "end_line": 10,
                                    "snippet": "def check_ollama(): return True",
                                }
                            ],
                        },
                    ],
                },
            }
        ]
        report = DeterministicReportSynthesizer().synthesize_report("int_filler", "org/repo", turns)
        assert all("for this one also" not in cr.statement.lower() for cr in report.claim_reviews)
        assert all(
            "for this one also" not in r.why_it_matters.lower() for r in report.revision_roadmap
        )
        assert "for this one also" in report.turn_scorecards[0].full_candidate_answer

    def test_resolved_contradiction_leaves_active_weaknesses_and_preserves_history(self) -> None:
        blueprint = {
            "concepts": [
                {
                    "concept_id": "c_queue",
                    "name": "Queue Backend",
                    "stage": "stage_3_engineering_decisions",
                    "relevant_modules": ["src/worker.ts"],
                }
            ]
        }
        turns = [
            {
                "turn_index": 0,
                "topic": "Queue Backend",
                "question": "How are background jobs queued?",
                "candidate_answer": "Jobs are queued in RabbitMQ.",
                "is_follow_up": False,
                "rubric": {"concept_id": "c_queue"},
                "evaluation": {
                    "overall_score": 3.2,
                    "correctness": False,
                    "claims": [
                        {
                            "claim_id": "c1",
                            "statement": "Jobs are queued in RabbitMQ.",
                            "category": "dependency",
                        }
                    ],
                    "verifications": [
                        {
                            "claim_id": "c1",
                            "verdict": "contradicted",
                            "evidence_basis": "contradicted",
                            "citations": [
                                {
                                    "file_path": "src/worker.ts",
                                    "start_line": 1,
                                    "end_line": 10,
                                    "snippet": "SELECT * FROM jobs FOR UPDATE SKIP LOCKED",
                                }
                            ],
                        }
                    ],
                    "discrepancies": [
                        {
                            "discrepancy_id": "d1",
                            "claimed_assertion": "Jobs are queued in RabbitMQ.",
                            "actual_codebase_behavior": "Uses PostgreSQL FOR UPDATE SKIP LOCKED",
                            "explanation": "Code uses PostgreSQL rather than RabbitMQ.",
                            "severity": "critical",
                            "evidence_citations": [
                                {"file_path": "src/worker.ts", "start_line": 1, "end_line": 10}
                            ],
                        }
                    ],
                },
            },
            {
                "turn_index": 1,
                "topic": "Queue Backend",
                "question": "Follow-up: check src/worker.ts — how are jobs actually leased?",
                "candidate_answer": (
                    "Sorry, jobs are leased from PostgreSQL using FOR UPDATE SKIP LOCKED "
                    "in leaseJob."
                ),
                "is_follow_up": True,
                "rubric": {"concept_id": "c_queue"},
                "evaluation": {
                    "overall_score": 8.3,
                    "correctness": True,
                    "claims": [
                        {
                            "claim_id": "c1",
                            "statement": (
                                "Jobs are leased from PostgreSQL using FOR UPDATE SKIP LOCKED."
                            ),
                            "category": "implementation",
                        }
                    ],
                    "verifications": [
                        {
                            "claim_id": "c1",
                            "verdict": "supported",
                            "evidence_basis": "verified_implementation",
                            "citations": [
                                {
                                    "file_path": "src/worker.ts",
                                    "start_line": 1,
                                    "end_line": 10,
                                    "snippet": "SELECT * FROM jobs FOR UPDATE SKIP LOCKED",
                                }
                            ],
                        }
                    ],
                    "discrepancies": [],
                },
            },
        ]
        report = DeterministicReportSynthesizer().synthesize_report(
            "int_res", "org/task-pulse", turns, blueprint=blueprint
        )
        # Historical score preserved: (3.2 + 8.3) / 2 = 5.75
        assert report.overall_score == 5.75
        assert len(report.discrepancy_explanations) == 1
        assert report.discrepancy_explanations[0].is_resolved is True
        # Resolved contradiction must not dominate active gaps, retry drills, or Priority 1 roadmap
        assert not any("Queue Backend" == cg.concept_name for cg in report.concept_gaps)
        assert not any(r.topic_or_concept == "Queue Backend" for r in report.revision_roadmap)
        assert not any(
            rq.topic == "Queue Backend" and not rq.is_extension_question
            for rq in report.retry_questions
        )
        assert report.executive_assessment is not None
        assert "Queue Backend" not in report.executive_assessment.top_improvement_opportunity

    def test_inapplicable_dimensions_show_not_assessed_and_preserve_overall_score(self) -> None:
        turns = [
            {
                "turn_index": 0,
                "topic": "Project Purpose",
                "question": "What problem led you to build this app?",
                "candidate_answer": "It automates manual resume screening for recruiters.",
                "evaluation": {
                    "overall_score": 7.5,
                    "correctness": True,
                    "dimensions": {
                        "technical_accuracy": {
                            "score": 4.5,
                            "rationale": "ok",
                            "strengths": ["Accurate"],
                            "gaps": [],
                        },
                        "implementation_depth": {
                            "score": 4.0,
                            "rationale": "ok",
                            "strengths": [],
                            "gaps": [],
                        },
                        "architectural_clarity": {
                            "score": 3.5,
                            "rationale": "ok",
                            "strengths": [],
                            "gaps": [],
                        },
                        "edge_case_awareness": {
                            "score": 2.5,
                            "rationale": "ok",
                            "strengths": [],
                            "gaps": [
                                "Did not discuss error handling, timeouts, or invalid inputs."
                            ],
                        },
                    },
                },
            }
        ]
        report = DeterministicReportSynthesizer().synthesize_report("int_dims", "org/app", turns)
        assert report.overall_score == 7.5
        by_name = {d.dimension_name: d for d in report.dimensional_breakdown}
        assert by_name["technical_accuracy"].applicable is True
        assert by_name["architectural_clarity"].applicable is True
        assert by_name["implementation_depth"].applicable is False
        assert by_name["edge_case_awareness"].applicable is False
        md = export_report_to_markdown(report)
        assert "| **Edge Case Awareness** | Not Assessed | Not Assessed |" in md
        assert "Did not discuss error handling, timeouts, or invalid inputs." not in md

    def test_partial_degradation_explanation_never_claims_omitted_error_handling(self) -> None:
        turns = [
            {
                "turn_index": 0,
                "topic": "Local Ollama Inference",
                "question": "Why Ollama and how does the health check behave?",
                "candidate_answer": (
                    "If Ollama is unreachable or the model is missing, the health endpoint "
                    "reports a degraded state to the user."
                ),
                "rubric": {
                    "applicable_dimensions": [
                        "technical_accuracy",
                        "architectural_clarity",
                        "edge_case_awareness",
                    ]
                },
                "evaluation": {
                    "overall_score": 8.0,
                    "correctness": True,
                    "weaknesses": ["Did not discuss error handling, timeouts, or invalid inputs."],
                    "dimensions": {
                        "technical_accuracy": {
                            "score": 4.5,
                            "applicable": True,
                            "strengths": ["Accurate"],
                            "gaps": [],
                        },
                        "implementation_depth": {
                            "score": 3.0,
                            "applicable": False,
                            "strengths": [],
                            "gaps": [],
                        },
                        "architectural_clarity": {
                            "score": 4.5,
                            "applicable": True,
                            "strengths": [],
                            "gaps": [],
                        },
                        "edge_case_awareness": {
                            "score": 2.5,
                            "applicable": True,
                            "strengths": [],
                            "gaps": [
                                "Did not discuss error handling, timeouts, or invalid inputs."
                            ],
                        },
                    },
                },
            }
        ]
        report = DeterministicReportSynthesizer().synthesize_report("int_ollama", "org/dost", turns)
        sc = report.turn_scorecards[0]
        assert not any("Did not discuss error handling" in g for g in sc.missing_reasoning)
        assert any("unavailability/degradation" in g for g in sc.missing_reasoning)

    def test_off_topic_and_relevance_diagnostic_cases(self) -> None:
        evaluator = FactCheckingEvaluator()
        chunks = [
            ContextChunkRef(
                file_path="src/webhooks/dispatcher.ts",
                start_line=1,
                end_line=25,
                symbol_name="dispatchWebhook",
                content=(
                    "export async function dispatchWebhook(u: string, b: string, k: string) {\n"
                    "  const sig = signPayload(k, b);\n"
                    "  return fetch(u, { method: 'POST', headers: { 'X-Sig': sig }, "
                    "signal: AbortSignal.timeout(5000) });\n"
                    "}"
                ),
            )
        ]
        q = (
            "How does `dispatchWebhook` in `src/webhooks/dispatcher.ts` "
            "handle signing and timeouts?"
        )

        # 1. Correct and relevant
        res_good = evaluator.evaluate(
            q,
            (
                "`dispatchWebhook` signs the payload via `signPayload` and enforces "
                "`AbortSignal.timeout(5000)`."
            ),
            chunks,
        )
        # 2. Technically correct but unrelated (PostgreSQL SKIP LOCKED instead of dispatcher)
        res_unrelated = evaluator.evaluate(
            q,
            (
                "PostgreSQL uses FOR UPDATE SKIP LOCKED inside transactions to prevent "
                "double-processing across workers."
            ),
            chunks,
        )
        # 3. Explicit uncertainty
        res_uncertain = evaluator.evaluate(q, "I am not sure how timeouts work there.", chunks)

        assert res_good.overall_score > res_unrelated.overall_score
        assert res_uncertain.overall_score < 5.0

    def test_seven_case_relevance_diagnostic_matrix(self) -> None:
        """Repository-contained reproduction of the 7 frozen V1 relevance diagnostic cases."""
        evaluator = FactCheckingEvaluator()
        chunks = [
            ContextChunkRef(
                file_path="src/webhooks/dispatcher.ts",
                start_line=1,
                end_line=25,
                symbol_name="dispatchWebhook",
                content=(
                    "export async function dispatchWebhook(u: string, b: string, k: string) {\n"
                    "  const sig = signPayload(k, b);\n"
                    "  return fetch(u, { method: 'POST', headers: { 'X-Sig': sig }, "
                    "signal: AbortSignal.timeout(5000) });\n"
                    "}"
                ),
            ),
            ContextChunkRef(
                file_path="src/queue/worker.ts",
                start_line=1,
                end_line=20,
                symbol_name="leaseJob",
                content=(
                    "export async function leaseJob(pool: Pool) {\n"
                    "  return pool.query('SELECT id FROM jobs WHERE status = $1 "
                    "FOR UPDATE SKIP LOCKED', ['pending']);\n"
                    "}"
                ),
            ),
        ]
        q = (
            "How does `dispatchWebhook` in `src/webhooks/dispatcher.ts` "
            "handle signing and timeouts?"
        )
        cases = {
            "full": (
                "`dispatchWebhook` signs the payload via `signPayload` and enforces "
                "`AbortSignal.timeout(5000)`."
            ),
            "unrelated": (
                "PostgreSQL uses FOR UPDATE SKIP LOCKED inside transactions to avoid "
                "double-processing."
            ),
            "wrong_module": (
                "`leaseJob` in `src/queue/worker.ts` queries pending rows with "
                "`FOR UPDATE SKIP LOCKED`."
            ),
            "keyword_stuffing": (
                "dispatchWebhook signPayload timeout HMAC webhooks dispatcher fetch "
                "signing timeouts."
            ),
            "partial": (
                "`dispatchWebhook` signs the payload using `signPayload`, though I didn't "
                "check timeouts."
            ),
            "fabricated_perf": (
                "`dispatchWebhook` handles 250,000 webhooks/sec with 99.999% SLA and "
                "sub-millisecond latency."
            ),
            "uncertainty": (
                "I am not sure how `dispatchWebhook` signs payloads or sets request timeouts."
            ),
        }
        results = {name: evaluator.evaluate(q, ans, chunks) for name, ans in cases.items()}

        # Documented frozen V1 baselines (see docs/evaluation_architecture.md §7)
        assert results["full"].overall_score == 8.4
        assert results["unrelated"].overall_score == 7.2
        assert results["wrong_module"].overall_score == 6.5
        assert results["keyword_stuffing"].overall_score == 4.4
        assert results["keyword_stuffing"].correctness is False
        assert results["partial"].overall_score == 8.6
        assert results["fabricated_perf"].overall_score == 5.7
        assert results["fabricated_perf"].correctness is False
        assert all(
            v.evidence_basis == EvidenceBasis.UNSUPPORTED
            for v in results["fabricated_perf"].verifications
        )
        assert results["uncertainty"].overall_score == 3.0
        assert results["uncertainty"].correctness is False

    def test_follow_up_turn_mapping_preserves_distinct_primary_ids(self) -> None:
        """Ensure follow-ups produce P{n}-F{k} without shifting subsequent primary question IDs."""
        turns: list[dict[str, Any]] = [
            {
                "turn_index": 0,
                "topic": "Queue Decision",
                "question": "Why PostgreSQL SKIP LOCKED?",
                "candidate_answer": "Jobs use RabbitMQ.",
                "is_follow_up": False,
                "evaluation": {"overall_score": 3.2, "correctness": False},
            },
            {
                "turn_index": 1,
                "topic": "Queue Decision",
                "question": "Earlier you noted RabbitMQ; which storage backs jobs?",
                "candidate_answer": "PostgreSQL FOR UPDATE SKIP LOCKED in leaseJob.",
                "is_follow_up": True,
                "evaluation": {"overall_score": 8.3, "correctness": True},
            },
            {
                "turn_index": 2,
                "topic": "Webhook Dispatch",
                "question": "How does `dispatchWebhook` enforce timeouts?",
                "candidate_answer": "Uses AbortSignal.timeout(5000).",
                "is_follow_up": False,
                "evaluation": {"overall_score": 8.5, "correctness": True},
            },
        ]
        report = DeterministicReportSynthesizer().synthesize_report("int_seq", "acme/queue", turns)
        assert [sc.question_id for sc in report.turn_scorecards] == ["P1", "P1-F1", "P2"]
        assert report.primary_questions_count == 2
        assert report.follow_up_questions_count == 1
        assert report.total_turns == 3

    def test_compound_performance_metric_decomposed_while_config_constants_verified(self) -> None:
        from backend.app.evaluation.evaluator import (
            has_unverified_performance_metric,
            split_performance_metric_clauses,
        )

        # Positive: config constants, timeouts, retry counts are NOT flagged as unverified metrics
        assert (
            has_unverified_performance_metric("Sets AbortSignal.timeout(5000) and max_retries=3.")
            is False
        )
        assert has_unverified_performance_metric("Uses batch_size=64 with port 8000.") is False

        # Negative: throughput, latency, SLA, concurrency capacity MUST be flagged
        assert (
            has_unverified_performance_metric(
                "throughput reaches 250,000 webhooks/sec with 99.999% SLA"
            )
            is True
        )
        assert (
            has_unverified_performance_metric("p99 latency under 5ms for 10,000 concurrent users")
            is True
        )

        parts = split_performance_metric_clauses(
            "Our Go scheduler persists tasks in MySQL and throughput reaches "
            "500,000 jobs/sec with 99.99% SLA."
        )
        assert len(parts) == 2
        assert "MySQL" in parts[0]
        assert "500,000 jobs/sec" in parts[1]

        # End-to-end evaluator check: implementation snippet must NOT verify throughput/SLA
        evaluator = FactCheckingEvaluator()
        chunks = [
            ContextChunkRef(
                file_path="pkg/scheduler/lock.go",
                start_line=1,
                end_line=15,
                symbol_name="AcquireTask",
                content=(
                    "func AcquireTask(db *sql.DB) error {\n"
                    '  _, err := db.Exec("SELECT id FROM tasks FOR UPDATE SKIP LOCKED")\n'
                    "  return err\n"
                    "}"
                ),
            )
        ]
        res = evaluator.evaluate(
            "How does `AcquireTask` lock tasks?",
            (
                "`AcquireTask` uses MySQL FOR UPDATE SKIP LOCKED and "
                "throughput reaches 500,000 jobs/sec with 99.99% SLA."
            ),
            chunks,
        )
        assert any(
            v.evidence_basis == EvidenceBasis.UNSUPPORTED
            and v.verdict == ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE
            for v in res.verifications
        )
        assert not any(
            v.evidence_basis == EvidenceBasis.VERIFIED_IMPLEMENTATION
            and "500,000" in next((c.statement for c in res.claims if c.claim_id == v.claim_id), "")
            for v in res.verifications
        )

    def test_report_level_overrides_persisted_unverified_metric_without_mutating_score(
        self,
    ) -> None:
        turns: list[dict[str, Any]] = [
            {
                "turn_index": 0,
                "topic": "Billing Pipeline",
                "question": "How does billing lock invoices?",
                "candidate_answer": (
                    "The Rust worker locks invoices in Postgres and throughput reaches "
                    "120,000 invoices/sec with 99.999% SLA."
                ),
                "evaluation": {
                    "overall_score": 8.2,
                    "correctness": True,
                    "claims": [
                        {
                            "claim_id": "c1",
                            "statement": (
                                "The Rust worker locks invoices in Postgres and throughput "
                                "reaches 120,000 invoices/sec with 99.999% SLA."
                            ),
                            "category": "implementation",
                        }
                    ],
                    "verifications": [
                        {
                            "claim_id": "c1",
                            "verdict": "supported",
                            "evidence_basis": "verified_implementation",
                            "reasoning": "Matched worker code.",
                            "citations": [
                                {
                                    "file_path": "src/billing/lock.rs",
                                    "start_line": 1,
                                    "end_line": 20,
                                    "symbol_name": "lock_invoice",
                                    "snippet": "fn lock_invoice() { /* SELECT FOR UPDATE */ }",
                                }
                            ],
                        }
                    ],
                },
            }
        ]
        report = DeterministicReportSynthesizer().synthesize_report(
            "int_perf_ov", "acme/billing", turns
        )
        assert report.overall_score == 8.2  # Official score preserved
        sc = report.turn_scorecards[0]
        assert any("120,000" in u for u in sc.unsupported_claims)
        assert not any("120,000" in e for e in sc.explained_correctly)
        metric_reviews = [cr for cr in report.claim_reviews if "120,000" in cr.statement]
        assert len(metric_reviews) == 1
        assert metric_reviews[0].evidence_basis == EvidenceBasis.UNSUPPORTED.value
        assert (
            metric_reviews[0].historical_evidence_basis
            == EvidenceBasis.VERIFIED_IMPLEMENTATION.value
        )
        md = export_report_to_markdown(report)
        assert "Historical upstream evaluation: Verified Implementation" in md

    def test_import_only_evidence_consistent_across_claims_highlights_and_outline(self) -> None:
        turns: list[dict[str, Any]] = [
            {
                "turn_index": 0,
                "topic": "API Routing",
                "question": "How do `src/api/orders.ts` and `src/ui/panel.tsx` divide logic?",
                "candidate_answer": (
                    "The endpoint `src/api/orders.ts` validates requests "
                    "and stores orders in Postgres."
                ),
                "evaluation": {
                    "overall_score": 7.5,
                    "correctness": True,
                    "claims": [
                        {
                            "claim_id": "c1",
                            "statement": (
                                "The endpoint `src/api/orders.ts` validates requests and stores "
                                "orders in Postgres."
                            ),
                            "category": "implementation",
                        }
                    ],
                    "verifications": [
                        {
                            "claim_id": "c1",
                            "verdict": "supported",
                            "evidence_basis": "verified_implementation",
                            "reasoning": "Matched src/api/other.ts",
                            "citations": [
                                {
                                    "file_path": "src/api/other.ts",
                                    "start_line": 1,
                                    "end_line": 2,
                                    "snippet": (
                                        'import { Router } from "express";\n'
                                        'import { db } from "./db";'
                                    ),
                                }
                            ],
                        }
                    ],
                },
            }
        ]
        report = DeterministicReportSynthesizer().synthesize_report("int_imp", "acme/orders", turns)
        assert report.overall_score == 7.5
        assert report.claim_reviews[0].evidence_basis == EvidenceBasis.INSUFFICIENT_EVIDENCE.value
        assert (
            report.claim_reviews[0].historical_evidence_basis
            == EvidenceBasis.VERIFIED_IMPLEMENTATION.value
        )
        assert not report.evidence_highlights
        sc = report.turn_scorecards[0]
        assert not any("validates requests" in e for e in sc.explained_correctly)
        assert any("validates requests" in u for u in sc.unsupported_claims)
        assert sc.suggested_answer_outline is not None
        assert sc.suggested_answer_outline.illustrative_example_answer is None
        assert sc.suggested_answer_outline.outline_note
        assert "import-level stubs" in sc.suggested_answer_outline.outline_note

    def test_illustrative_answer_gate_rejects_praise_instructions_and_candidate_echo(self) -> None:
        blueprint = {
            "concepts": [
                {
                    "concept_id": "c_impl",
                    "name": "Auth Middleware",
                    "stage": "stage_4_implementation_investigation",
                    "description": (
                        "Inspect implementation details in `src/auth.py` for JWT checks."
                    ),
                    "relevant_modules": ["src/auth.py"],
                }
            ]
        }
        turns: list[dict[str, Any]] = [
            {
                "turn_index": 0,
                "topic": "Auth Middleware",
                "question": "How does `src/auth.py` verify tokens?",
                "candidate_answer": "auth middleware verifys jwt tokn and retruns 401 when expire",
                "rubric": {"concept_id": "c_impl"},
                "evaluation": {
                    "overall_score": 8.0,
                    "correctness": True,
                    "strengths": [
                        "Considered defensive error handling or invalid conditions.",
                        "Explained primary motivation for the chosen design.",
                    ],
                    "claims": [
                        {
                            "claim_id": "c1",
                            "statement": (
                                "auth middleware verifys jwt tokn and retruns 401 when expire"
                            ),
                            "category": "implementation",
                        }
                    ],
                    "verifications": [
                        {
                            "claim_id": "c1",
                            "verdict": "supported",
                            "evidence_basis": "verified_implementation",
                            "citations": [
                                {
                                    "file_path": "src/auth.py",
                                    "start_line": 10,
                                    "end_line": 25,
                                    "symbol_name": "verify_jwt",
                                    "snippet": "def verify_jwt(tok):\n    return decode(tok)",
                                }
                            ],
                        }
                    ],
                },
            }
        ]
        report = DeterministicReportSynthesizer().synthesize_report(
            "int_gate", "acme/auth", turns, blueprint=blueprint
        )
        outline = report.turn_scorecards[0].suggested_answer_outline
        assert outline is not None
        assert outline.illustrative_example_answer is None
        assert outline.evidence_sufficient_for_example is False
