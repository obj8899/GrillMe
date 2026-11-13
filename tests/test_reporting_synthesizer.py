"""Unit tests for the Phase 5 report synthesizer engine."""

from typing import Any

from backend.app.evaluation.models import (
    ClaimVerdict,
    DiscrepancySeverity,
)
from backend.app.interview.engine.models import FinalReportResult
from backend.app.reporting.models import (
    ComprehensiveReport,
    PerformanceBand,
)
from backend.app.reporting.synthesizer import (
    DeterministicReportSynthesizer,
    MockReportSynthesizer,
)


def _make_sample_turn(
    turn_index: int,
    topic: str,
    question: str,
    answer: str,
    overall_score: float,
    dimensions: dict[str, Any] | None = None,
    verifications: list[dict[str, Any]] | None = None,
    discrepancies: list[dict[str, Any]] | None = None,
    claims: list[dict[str, Any]] | None = None,
    is_follow_up: bool = False,
    strengths: list[str] | None = None,
    weaknesses: list[str] | None = None,
) -> dict[str, Any]:
    """Helper to construct a realistic turn record matching Phase 4 structure."""
    if dimensions is None:
        scaled = max(1.0, min(5.0, round(overall_score / 2.0, 1)))
        dimensions = {
            "technical_accuracy": {
                "score": scaled,
                "rationale": f"Accurate evaluation on {topic}",
                "strengths": [f"Grounded knowledge of {topic}"],
                "gaps": [],
            },
            "implementation_depth": {
                "score": scaled,
                "rationale": f"Implementation detail on {topic}",
                "strengths": [],
                "gaps": [],
            },
            "architectural_clarity": {
                "score": scaled,
                "rationale": f"Boundary understanding on {topic}",
                "strengths": [],
                "gaps": [],
            },
            "edge_case_awareness": {
                "score": scaled,
                "rationale": f"Edge cases on {topic}",
                "strengths": [],
                "gaps": [],
            },
        }

    return {
        "turn_index": turn_index,
        "topic": topic,
        "question": question,
        "candidate_answer": answer,
        "is_follow_up": is_follow_up,
        "created_at": "2026-11-06T18:00:00Z",
        "answered_at": "2026-11-06T18:02:00Z",
        "evaluation": {
            "overall_score": overall_score,
            "overall_turn_score": overall_score,
            "correctness": overall_score >= 5.0,
            "strengths": strengths or [f"Good response on {topic}"],
            "weaknesses": weaknesses or [],
            "feedback": f"Constructive feedback for {topic}",
            "dimensions": dimensions,
            "claims": claims or [],
            "verifications": verifications or [],
            "discrepancies": discrepancies or [],
        },
    }


class TestDeterministicReportSynthesizer:
    """Comprehensive tests for DeterministicReportSynthesizer."""

    def test_overall_score_calculation_and_rounding(self) -> None:
        synthesizer = DeterministicReportSynthesizer()
        turns = [
            _make_sample_turn(0, "Persistence", "Explain SQLite", "Uses SQLite WAL", 8.0),
            _make_sample_turn(1, "Ingestion", "Explain AST", "Uses tree-sitter", 6.0),
            _make_sample_turn(2, "RAG", "Explain Chroma", "Uses ChromaDB vector store", 7.5),
        ]

        report = synthesizer.synthesize_report(
            interview_id="int_score_1",
            repo_id="test-org/repo",
            turns=turns,
        )

        # (8.0 + 6.0 + 7.5) / 3 = 7.1666... -> rounded to 7.17
        assert report.total_turns == 3
        assert report.overall_score == 7.17
        assert report.performance_band == PerformanceBand.PROFICIENT

    def test_four_dimension_aggregation_with_canonical_keys(self) -> None:
        synthesizer = DeterministicReportSynthesizer()
        dims_1 = {
            "technical_accuracy": {
                "score": 4.5,
                "rationale": "Very accurate",
                "strengths": ["Deep SQLite understanding"],
                "gaps": [],
            },
            "implementation_depth": {
                "score": 4.0,
                "rationale": "Good depth",
                "strengths": ["Detailed pragmas"],
                "gaps": [],
            },
            "architectural_clarity": {
                "score": 3.5,
                "rationale": "Clear boundaries",
                "strengths": [],
                "gaps": ["Lacks diagram clarity"],
            },
            "edge_case_awareness": {
                "score": 3.0,
                "rationale": "Average error handling",
                "strengths": [],
                "gaps": ["Did not mention busy timeouts"],
            },
        }
        dims_2 = {
            "technical_accuracy": {
                "score": 3.5,
                "rationale": "Moderate accuracy",
                "strengths": [],
                "gaps": ["Missed AST node types"],
            },
            "implementation_depth": {
                "score": 3.0,
                "rationale": "Shallow depth",
                "strengths": [],
                "gaps": ["Did not explain parser queries"],
            },
            "architectural_clarity": {
                "score": 4.0,
                "rationale": "Good boundaries",
                "strengths": ["Clear layer separation"],
                "gaps": [],
            },
            "edge_case_awareness": {
                "score": 4.0,
                "rationale": "Handled malformed syntax",
                "strengths": ["Defensive error fallback"],
                "gaps": [],
            },
        }

        turns = [
            _make_sample_turn(0, "Persistence", "Q1", "A1", 7.5, dimensions=dims_1),
            _make_sample_turn(1, "Ingestion", "Q2", "A2", 6.5, dimensions=dims_2),
        ]

        report = synthesizer.synthesize_report(
            interview_id="int_dims_1",
            repo_id="test-org/repo",
            turns=turns,
        )

        dim_map = {d.dimension_name: d for d in report.dimensional_breakdown}
        assert set(dim_map.keys()) == {
            "technical_accuracy",
            "implementation_depth",
            "architectural_clarity",
            "edge_case_awareness",
        }

        # Check technical_accuracy: (4.5 + 3.5) / 2 = 4.0 -> ten scale 8.0
        assert dim_map["technical_accuracy"].average_score == 4.0
        assert dim_map["technical_accuracy"].ten_scale_score == 8.0
        assert "Deep SQLite understanding" in dim_map["technical_accuracy"].top_strengths

        # Check implementation_depth: (4.0 + 3.0) / 2 = 3.5 -> ten scale 7.0
        assert dim_map["implementation_depth"].average_score == 3.5
        assert dim_map["implementation_depth"].ten_scale_score == 7.0

        # Check edge_case_awareness: (3.0 + 4.0) / 2 = 3.5 -> ten scale 7.0
        assert dim_map["edge_case_awareness"].average_score == 3.5
        assert "Defensive error fallback" in dim_map["edge_case_awareness"].top_strengths

    def test_topic_aggregation_and_follow_up_turns(self) -> None:
        synthesizer = DeterministicReportSynthesizer()
        turns = [
            # Topic: Persistence - initial turn 6.0, follow-up turn 8.0 -> average 7.0 (proficient)
            _make_sample_turn(0, "Persistence", "Q1", "A1", 6.0, is_follow_up=False),
            _make_sample_turn(
                1, "Persistence", "Q1 Follow-up", "A1 detailed", 8.0, is_follow_up=True
            ),
            # Topic: Ingestion - single turn 5.5 -> average 5.5 (needs improvement)
            _make_sample_turn(2, "Ingestion", "Q2", "A2", 5.5, is_follow_up=False),
        ]

        report = synthesizer.synthesize_report(
            interview_id="int_topics_1",
            repo_id="test-org/repo",
            turns=turns,
        )

        topic_map = {t.topic_name: t for t in report.topic_breakdowns}
        assert "Persistence" in topic_map
        assert "Ingestion" in topic_map

        # Persistence average = (6.0 + 8.0) / 2 = 7.0
        assert topic_map["Persistence"].turns_count == 2
        assert topic_map["Persistence"].average_score == 7.0
        assert topic_map["Persistence"].status == "proficient"

        # Ingestion average = 5.5
        assert topic_map["Ingestion"].turns_count == 1
        assert topic_map["Ingestion"].average_score == 5.5
        assert topic_map["Ingestion"].status == "needs_improvement"

        # Verified strong and weak topics partition correctly
        assert "Persistence" in report.strong_topics
        assert "Ingestion" in report.weak_topics

    def test_empty_turns_returns_safe_report(self) -> None:
        synthesizer = DeterministicReportSynthesizer()
        report = synthesizer.synthesize_report(
            interview_id="int_empty",
            repo_id="test-org/repo",
            turns=[],
        )

        assert report.total_turns == 0
        assert report.overall_score == 0.0
        assert report.performance_band == PerformanceBand.NEEDS_WORK
        assert "No evaluated interview turns recorded" in report.executive_summary
        assert report.dimensional_breakdown == []
        assert report.topic_breakdowns == []
        assert report.weak_topics == []
        assert report.strong_topics == []
        assert report.evidence_highlights == []
        assert report.discrepancy_explanations == []
        assert report.retry_questions == []
        assert report.turn_scorecards == []

    def test_incomplete_turn_data_fallback_gracefully(self) -> None:
        synthesizer = DeterministicReportSynthesizer()
        # Incomplete turn missing evaluation, topic, question, etc.
        turns: list[dict[str, Any]] = [
            {"turn_index": 0},
            {"turn_index": 1, "topic": "General", "evaluation": {}},
        ]

        report = synthesizer.synthesize_report(
            interview_id="int_incomplete",
            repo_id="test-org/repo",
            turns=turns,
        )

        assert report.total_turns == 2
        assert report.overall_score == 0.0
        assert report.performance_band == PerformanceBand.NEEDS_WORK
        assert len(report.dimensional_breakdown) == 4
        assert len(report.topic_breakdowns) == 1
        assert len(report.turn_scorecards) == 2

    def test_evidence_highlights_extracted_without_fabrication(self) -> None:
        synthesizer = DeterministicReportSynthesizer()
        verifications = [
            {
                "claim_id": "c1",
                "verdict": "supported",
                "reasoning": "SQLite WAL configuration verified in checkpointer module.",
                "citations": [
                    {
                        "file_path": "backend/app/interview/checkpointer.py",
                        "start_line": 20,
                        "end_line": 40,
                        "symbol_name": "get_checkpointer",
                        "snippet": "conn.execute('PRAGMA journal_mode=WAL;')",
                    }
                ],
            }
        ]

        turns = [
            _make_sample_turn(
                0,
                "Persistence",
                "Q1",
                "A1",
                8.5,
                verifications=verifications,
            )
        ]

        report = synthesizer.synthesize_report(
            interview_id="int_evidence_1",
            repo_id="test-org/repo",
            turns=turns,
        )

        assert len(report.evidence_highlights) == 1
        hl = report.evidence_highlights[0]
        assert hl.file_path == "backend/app/interview/checkpointer.py"
        assert hl.start_line == 20
        assert hl.end_line == 40
        assert hl.symbol_name == "get_checkpointer"
        assert hl.verdict == ClaimVerdict.SUPPORTED
        assert "SQLite WAL" in hl.explanation

    def test_claim_quote_resolved_from_matching_claim_id(self) -> None:
        synthesizer = DeterministicReportSynthesizer()
        claims = [
            {
                "claim_id": "c1",
                "statement": "We execute PRAGMA journal_mode=WAL on connection setup.",
                "quote": "conn.execute('PRAGMA journal_mode=WAL;')",
            }
        ]
        verifications = [
            {
                "claim_id": "c1",
                "verdict": "supported",
                "reasoning": "WAL mode is verified in checkpointer.py.",
                "citations": [
                    {
                        "file_path": "backend/app/interview/checkpointer.py",
                        "start_line": 25,
                        "end_line": 35,
                    }
                ],
            }
        ]
        turns = [
            _make_sample_turn(
                0,
                "Persistence",
                "Explain WAL",
                "We set WAL mode",
                9.0,
                claims=claims,
                verifications=verifications,
            )
        ]
        report = synthesizer.synthesize_report(
            interview_id="int_quote_res",
            repo_id="test-org/repo",
            turns=turns,
        )
        assert len(report.evidence_highlights) == 1
        hl = report.evidence_highlights[0]
        # Must resolve to the candidate's actual claim statement from claims
        assert hl.claim_quote == "We execute PRAGMA journal_mode=WAL on connection setup."

    def test_unverified_insufficient_evidence_citations_excluded(self) -> None:
        synthesizer = DeterministicReportSynthesizer()
        verifications = [
            {
                "claim_id": "c1",
                "verdict": "unverified_insufficient_evidence",
                "reasoning": "Repository context does not contain enough evidence.",
                "citations": [
                    {
                        "file_path": "backend/app/interview/checkpointer.py",
                        "start_line": 10,
                        "end_line": 15,
                    }
                ],
            }
        ]
        turns = [
            _make_sample_turn(
                0,
                "Persistence",
                "Explain Redis",
                "We use Redis",
                5.0,
                verifications=verifications,
            )
        ]
        report = synthesizer.synthesize_report(
            interview_id="int_unverified",
            repo_id="test-org/repo",
            turns=turns,
        )
        # Unverified claim citation must be excluded from positive highlights
        assert len(report.evidence_highlights) == 0

    def test_discrepancy_explanations_extracted_accurately(self) -> None:
        synthesizer = DeterministicReportSynthesizer()
        discrepancies = [
            {
                "discrepancy_id": "disc_1",
                "claim_id": "c1",
                "claimed_assertion": "We use Redis cluster for state storage",
                "actual_codebase_behavior": "State storage uses embedded SQLite SqliteSaver",
                "severity": "critical",
                "explanation": (
                    "Candidate asserted an external Redis architecture, but the codebase "
                    "implements embedded SQLite checkpointing."
                ),
                "evidence_citations": [
                    {
                        "file_path": "backend/app/interview/checkpointer.py",
                        "start_line": 15,
                        "end_line": 35,
                    }
                ],
            }
        ]

        turns = [
            _make_sample_turn(
                0,
                "Persistence",
                "Q1",
                "A1",
                4.0,
                discrepancies=discrepancies,
            )
        ]

        report = synthesizer.synthesize_report(
            interview_id="int_disc_1",
            repo_id="test-org/repo",
            turns=turns,
        )

        assert len(report.discrepancy_explanations) == 1
        disc = report.discrepancy_explanations[0]
        assert disc.topic == "Persistence"
        assert disc.severity == DiscrepancySeverity.CRITICAL
        assert "Redis cluster" in disc.candidate_assertion
        assert "embedded SQLite" in disc.codebase_reality
        assert disc.citation.file_path == "backend/app/interview/checkpointer.py"

    def test_retry_questions_targeted_to_discrepancies_and_weaknesses(self) -> None:
        synthesizer = DeterministicReportSynthesizer()
        discrepancies = [
            {
                "discrepancy_id": "disc_1",
                "claim_id": "c1",
                "claimed_assertion": "We use Redis cluster for state storage",
                "actual_codebase_behavior": "State storage uses embedded SQLite SqliteSaver",
                "severity": "critical",
                "explanation": "Contradiction against embedded SQLite checkpointer.",
                "evidence_citations": [
                    {"file_path": "backend/app/interview/checkpointer.py", "start_line": 15}
                ],
            }
        ]

        turns = [
            # Discrepancy in Persistence
            _make_sample_turn(0, "Persistence", "Q1", "A1", 4.0, discrepancies=discrepancies),
            # Weakness without discrepancy in Ingestion
            _make_sample_turn(1, "Ingestion", "Q2", "A2", 5.0),
            # Strong performance in RAG
            _make_sample_turn(2, "RAG", "Q3", "A3", 9.0),
        ]

        report = synthesizer.synthesize_report(
            interview_id="int_retry_1",
            repo_id="test-org/repo",
            turns=turns,
        )

        # Should generate 2 retry practice questions (1 for discrepancy, 1 for Ingestion weakness)
        # RAG is proficient (9.0) so no retry question for RAG
        assert len(report.retry_questions) == 2
        topics_covered = [rq.topic for rq in report.retry_questions]
        assert "Persistence" in topics_covered
        assert "Ingestion" in topics_covered
        assert "RAG" not in topics_covered

        persistence_q = next(rq for rq in report.retry_questions if rq.topic == "Persistence")
        assert persistence_q.code_reference_file == "backend/app/interview/checkpointer.py"
        assert persistence_q.difficulty == "senior"

    def test_deterministic_output_across_repeated_runs(self) -> None:
        synthesizer = DeterministicReportSynthesizer()
        turns = [
            _make_sample_turn(0, "Persistence", "Q1", "A1", 7.5),
            _make_sample_turn(1, "Ingestion", "Q2", "A2", 6.0),
            _make_sample_turn(2, "RAG", "Q3", "A3", 8.5),
        ]

        report1 = synthesizer.synthesize_report(
            interview_id="int_det",
            repo_id="test-org/repo",
            turns=turns,
            created_at="2026-11-06T18:00:00Z",
            completed_at="2026-11-06T18:15:00Z",
        )
        report2 = synthesizer.synthesize_report(
            interview_id="int_det",
            repo_id="test-org/repo",
            turns=turns,
            created_at="2026-11-06T18:00:00Z",
            completed_at="2026-11-06T18:15:00Z",
        )

        assert report1.model_dump() == report2.model_dump()

    def test_backward_compatibility_adapter(self) -> None:
        synthesizer = DeterministicReportSynthesizer()
        turns = [
            _make_sample_turn(0, "Persistence", "Q1", "A1", 8.0),
            _make_sample_turn(1, "Ingestion", "Q2", "A2", 5.0),
        ]

        report = synthesizer.synthesize_report(
            interview_id="int_compat",
            repo_id="owner/repo",
            turns=turns,
        )

        final_result = report.to_final_report_result()
        assert isinstance(final_result, FinalReportResult)
        assert final_result.interview_id == "int_compat"
        assert final_result.repo_id == "owner/repo"
        assert final_result.total_turns == 2
        assert final_result.average_score == 6.5
        assert "Persistence" in final_result.strong_topics
        assert "Ingestion" in final_result.weak_topics

    def test_synthesize_from_state_convenience_adapter(self) -> None:
        synthesizer = DeterministicReportSynthesizer()
        state = {
            "interview_id": "int_state_1",
            "repo_id": "test-org/repo",
            "candidate_id": "dev_alex",
            "created_at": "2026-11-06T18:00:00Z",
            "updated_at": "2026-11-06T18:20:00Z",
            "turns": [
                _make_sample_turn(0, "Persistence", "Q1", "A1", 8.0),
            ],
        }

        report = synthesizer.synthesize_from_state(state)
        assert report.interview_id == "int_state_1"
        assert report.candidate_id == "dev_alex"
        assert report.total_turns == 1
        assert report.overall_score == 8.0

    def test_mock_report_synthesizer_override_behavior(self) -> None:
        dummy_report = ComprehensiveReport(
            interview_id="dummy_int",
            repo_id="dummy_repo",
            created_at="2026-11-06T18:00:00Z",
            completed_at="2026-11-06T18:15:00Z",
            total_turns=1,
            overall_score=9.5,
            executive_summary="Custom mock summary",
        )
        mock_syn = MockReportSynthesizer(override_report=dummy_report)

        result = mock_syn.synthesize_report(
            interview_id="other_int",
            repo_id="other_repo",
            turns=[],
        )
        assert result.interview_id == "dummy_int"
        assert result.overall_score == 9.5
        assert result.executive_summary == "Custom mock summary"
