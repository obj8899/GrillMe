"""Phase 8B offline tests for question-aware rubrics, evidence integrity, and calibration."""

from typing import Any
from unittest.mock import MagicMock

from backend.app.evaluation.evaluator import FactCheckingEvaluator
from backend.app.evaluation.models import (
    ClaimCategory,
    ClaimVerdict,
    DimensionScore,
    EvaluationDimensions,
    EvidenceBasis,
    ExtractedClaim,
)
from backend.app.evaluation.pipeline import EvaluationPipeline
from backend.app.intelligence.blueprint import InterviewBlueprintGenerator, InterviewStage
from backend.app.intelligence.coverage import ConceptStatus, UnderstandingStatus
from backend.app.intelligence.diversity import InvestigationAngle
from backend.app.intelligence.memory import ConversationMemoryController
from backend.app.intelligence.models import (
    DataFlowSummary,
    DecisionSummary,
    ModuleSummary,
    RepositoryKnowledgeProfile,
)
from backend.app.intelligence.question_generator import (
    build_aligned_rubric,
    build_generation_context,
)
from backend.app.intelligence.question_models import GeneratedQuestionPayload
from backend.app.interview.engine.models import (
    ContextChunkRef,
    EvaluationRubric,
    infer_question_dimension_policy,
)
from backend.app.interview.state import create_initial_interview_state
from backend.app.rag.evidence_selection import is_import_only_chunk, select_diverse_evidence
from backend.app.rag.models import QueryResult, SearchResponse
from backend.app.rag.services.retrieval_service import RetrievalService
from backend.app.reporting.markdown_exporter import export_report_to_markdown
from backend.app.reporting.synthesizer import DeterministicReportSynthesizer


def _sample_profile() -> RepositoryKnowledgeProfile:
    return RepositoryKnowledgeProfile(
        repo_id="org/shortlister",
        project_name="Shortlister",
        purpose="Staged AI screening assistant that ranks candidates with explainable criteria.",
        problem_statement="Manual resume screening is slow, inconsistent, and opaque.",
        system_architecture="Next.js App Router frontend/API connected to Supabase and Gemini.",
        key_modules=[
            ModuleSummary(
                file_path="app/api/candidates/route.ts",
                purpose="Candidate API endpoint interacting with Supabase.",
                key_symbols=["POST"],
            ),
            ModuleSummary(
                file_path="lib/hardFilter.ts",
                purpose="Stage 1 deterministic skill eligibility filter.",
                key_symbols=["runHardFilter"],
            ),
        ],
        data_flows=[
            DataFlowSummary(
                flow_name="Screening Funnel",
                description="Progressive 4-stage candidate narrowing.",
                entry_point="app/api/candidates/route.ts",
                stages=["hardFilter", "embeddings", "evaluator", "rank"],
            )
        ],
        engineering_decisions=[
            DecisionSummary(
                decision="Use deterministic filters and embeddings before Gemini evaluation.",
                rationale="Reduces LLM cost and latency while keeping decisions auditable.",
                trade_offs=["Requires tuning early filter thresholds to avoid false negatives"],
            )
        ],
        verified_facts=["lib/hardFilter.ts exports runHardFilter"],
        inferences=["Stage ordering avoids LLM calls on ineligible applicants"],
        known_limitations=["Threshold calibration needed for strict skill rules"],
        unknown_areas=[],
        generated_at="2026-12-15T00:00:00Z",
        content_hash="abc12345",
    )


class TestQuestionAwareRubricsAndNormalizedScoring:
    """Verify applicable dimensions follow question intent and exclude untested criteria."""

    def setup_method(self) -> None:
        self.evaluator = FactCheckingEvaluator()

    def test_project_motivation_excludes_implementation_and_edge_case_penalties(self) -> None:
        q = (
            "What specific challenges in traditional recruitment and candidate screening "
            "workflows led you to build Shortlister?"
        )
        ans = (
            "I built Shortlister to address manual resume screening bottlenecks, inconsistent "
            "candidate evaluation, and lack of transparency so recruiters can review ranked "
            "shortlists with manual override control."
        )
        readme = ContextChunkRef(
            file_path="README.md",
            start_line=1,
            end_line=40,
            content=(
                "# Shortlister\nA staged AI pipeline that narrows candidates into a ranked "
                "shortlist for recruiters with manual override transparency."
            ),
            language="markdown",
            score=0.9,
        )
        dims, weights = infer_question_dimension_policy(
            q, stage=InterviewStage.PROJECT_UNDERSTANDING.value
        )
        assert dims == ["technical_accuracy", "architectural_clarity"]
        assert abs(sum(weights.values()) - 1.0) < 1e-6

        res = self.evaluator.evaluate(question=q, candidate_answer=ans, context_chunks=[readme])
        assert res.dimensions is not None
        assert res.dimensions.implementation_depth.applicable is False
        assert res.dimensions.edge_case_awareness.applicable is False
        assert res.dimensions.technical_accuracy.applicable is True
        assert res.dimensions.architectural_clarity.applicable is True
        assert res.overall_score >= 8.0
        # Must not inject irrelevant implementation or timeout gaps
        joined_gaps = " ".join(res.weaknesses).lower()
        assert "state transitions" not in joined_gaps
        assert "timeouts" not in joined_gaps
        assert "invalid inputs" not in joined_gaps

    def test_architecture_without_edge_case_question_does_not_penalize_timeouts(self) -> None:
        q = (
            "How do `app/api/candidates/route.ts` and `app/admin/page.tsx` divide "
            "responsibilities across Next.js and Supabase?"
        )
        ans = (
            "Next.js App Router separates API route handlers from the dashboard UI, while "
            "`app/api/candidates/route.ts` queries and stores candidate records in Supabase and "
            "`app/admin/page.tsx` renders ranked candidates."
        )
        handler = ContextChunkRef(
            file_path="app/api/candidates/route.ts",
            start_line=9,
            end_line=45,
            symbol_name="POST",
            content=(
                "export async function POST(req: NextRequest) {\n"
                "  const { data } = await supabase.from('candidates').insert(payload);\n"
                "  return NextResponse.json(data);\n}"
            ),
            language="typescript",
            score=0.91,
        )
        res = self.evaluator.evaluate(question=q, candidate_answer=ans, context_chunks=[handler])
        assert res.dimensions is not None
        assert res.dimensions.edge_case_awareness.applicable is False
        assert res.overall_score >= 8.5
        assert "timeouts" not in " ".join(res.weaknesses).lower()

    def test_decision_question_asking_degradation_assesses_edge_cases(self) -> None:
        q = (
            "What led to local-first inference via Ollama, and how does the application "
            "handle situations where local model availability degrades?"
        )
        ans = (
            "I chose Ollama for privacy and zero cloud cost, trading off local hardware speed. "
            "When Ollama is unavailable or unreachable, `read_health` reports a degraded status."
        )
        health_chunk = ContextChunkRef(
            file_path="backend/src/dostoevsky_ai/api/health.py",
            start_line=26,
            end_line=38,
            symbol_name="read_health",
            content=(
                "def read_health():\n"
                "    status = ollama_client.check_connectivity()\n"
                "    return HealthResponse(status='degraded' if not status.ok else 'ok')"
            ),
            language="python",
            score=0.9,
        )
        res = self.evaluator.evaluate(
            question=q, candidate_answer=ans, context_chunks=[health_chunk]
        )
        assert res.dimensions is not None
        assert res.dimensions.edge_case_awareness.applicable is True
        assert res.dimensions.edge_case_awareness.score >= 4.0

    def test_normalized_weighted_average_excludes_inapplicable_dimensions(self) -> None:
        dims = EvaluationDimensions(
            technical_accuracy=DimensionScore(
                score=4.5, rationale="Verified.", applicable=True, weight=0.6
            ),
            implementation_depth=DimensionScore(
                score=1.0, rationale="Ignored.", applicable=False, weight=0.0
            ),
            architectural_clarity=DimensionScore(
                score=4.0, rationale="Clear.", applicable=True, weight=0.4
            ),
            edge_case_awareness=DimensionScore(
                score=1.0, rationale="Ignored.", applicable=False, weight=0.0
            ),
        )
        # Weighted average over applicable dims: (4.5 * 0.6 + 4.0 * 0.4) / 1.0 = 4.3 -> 8.6
        assert dims.average_score() == 4.3
        assert dims.to_ten_scale() == 8.6

    def test_stage1_aligned_rubric_avoids_unrelated_route_keypoints(self) -> None:
        bp = InterviewBlueprintGenerator().generate_from_profile(_sample_profile())
        state = create_initial_interview_state(
            "int_rb",
            "org/shortlister",
            blueprint=bp.model_dump(mode="json"),
            memory=ConversationMemoryController.initialize(bp).to_dict(),
            current_plan={
                "stage": InterviewStage.PROJECT_UNDERSTANDING.value,
                "concept_id": "stage1_project_purpose",
                "concept_name": "Project Purpose & Problem Statement",
                "objective": "Understand problem solved",
                "angle": InvestigationAngle.PURPOSE_AND_VALUE.value,
                "target_modules": ["app/api/candidates/route.ts", "lib/hardFilter.ts"],
            },
        )
        ctx, _ = build_generation_context(state)
        payload = GeneratedQuestionPayload(
            question_text="What recruitment challenges motivated building Shortlister?",
            concept_id=ctx.concept_id,
            investigation_angle=InvestigationAngle.PURPOSE_AND_VALUE.value,
            question_intent="Assess project motivation and target users.",
        )
        rubric, _ = build_aligned_rubric(ctx, payload)
        assert rubric.applicable_dimensions == ["technical_accuracy", "architectural_clarity"]
        assert "app/api/candidates/route.ts" not in rubric.key_points


class TestEvidenceIntegrityAndRetrievalQuality:
    """Verify epistemic distinctions, import-header filtering, and per-citation attribution."""

    def setup_method(self) -> None:
        self.evaluator = FactCheckingEvaluator()

    def test_import_only_chunk_does_not_prove_database_write_behavior(self) -> None:
        import_chunk = ContextChunkRef(
            file_path="app/api/role/route.ts",
            start_line=1,
            end_line=3,
            content=(
                'import { NextResponse } from "next/server";\n'
                'import { supabase } from "@/lib/supabaseClient";'
            ),
            language="typescript",
            score=0.92,
        )
        assert is_import_only_chunk(import_chunk.content, file_path=import_chunk.file_path)

        res = self.evaluator.evaluate(
            question="How does `app/api/role/route.ts` store candidate records?",
            candidate_answer=(
                "The endpoint interacts with Supabase to retrieve and store candidate records."
            ),
            context_chunks=[import_chunk],
        )
        assert res.verifications
        v = res.verifications[0]
        assert v.verdict == ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE
        assert v.evidence_basis == EvidenceBasis.INSUFFICIENT_EVIDENCE
        assert "import" in v.reasoning.lower()
        assert res.grounded_in_evidence is False

    def test_readme_vs_implementation_distinction(self) -> None:
        readme_chunk = ContextChunkRef(
            file_path="README.md",
            start_line=10,
            end_line=30,
            content=(
                "Uses staged eligibility filtering and cosine similarity ranking for candidates."
            ),
            language="markdown",
            score=0.88,
        )
        claim = ExtractedClaim(
            claim_id="c1",
            statement=(
                "Shortlister uses staged eligibility filtering and cosine similarity ranking."
            ),
            category=ClaimCategory.IMPLEMENTATION,
        )
        res = self.evaluator.evaluate(
            question="How does the 4-stage pipeline evaluate candidates?",
            candidate_answer=claim.statement,
            context_chunks=[readme_chunk],
            claims=[claim],
        )
        v = res.verifications[0]
        assert v.verdict == ClaimVerdict.SUPPORTED
        assert v.evidence_basis == EvidenceBasis.DOCUMENTED
        assert "documentation" in v.reasoning.lower()
        # Documentation alone must NOT claim runtime code proof
        assert res.grounded_in_evidence is False

    def test_candidate_reported_motivation_vs_unsupported_benchmark(self) -> None:
        ans = (
            "We chose a staged funnel primarily to optimize LLM costs and keep human oversight. "
            "The pipeline processes 50000 requests per second under 5 ms latency."
        )
        res = self.evaluator.evaluate(
            question="Why did you order the screening pipeline in stages?",
            candidate_answer=ans,
            context_chunks=[
                ContextChunkRef(
                    file_path="lib/hardFilter.ts",
                    start_line=1,
                    end_line=15,
                    symbol_name="runHardFilter",
                    content=(
                        "export function runHardFilter(skills: string[]) "
                        "{ return skills.length > 0; }"
                    ),
                    language="typescript",
                )
            ],
        )
        bases = [v.evidence_basis for v in res.verifications]
        assert EvidenceBasis.CANDIDATE_REPORTED in bases
        assert EvidenceBasis.UNSUPPORTED in bases
        assert len(res.discrepancies) == 0

    def test_similar_file_paths_maintain_independent_citation_ownership(self) -> None:
        role_chunk = ContextChunkRef(
            file_path="app/api/role/route.ts",
            start_line=4,
            end_line=12,
            symbol_name="GET",
            content=(
                "export async function GET() {\n"
                "  return supabase.from('roles').select('*').single();\n}"
            ),
            language="typescript",
            score=0.9,
        )
        roles_chunk = ContextChunkRef(
            file_path="app/api/roles/route.ts",
            start_line=4,
            end_line=16,
            symbol_name="GET",
            content=(
                "export async function GET() {\n"
                "  return supabase.from('roles').select('id, title');\n}"
            ),
            language="typescript",
            score=0.89,
        )
        res = self.evaluator.evaluate(
            question="How do the role endpoints query Supabase?",
            candidate_answer="The roles endpoints query Supabase from the roles table via GET.",
            context_chunks=[role_chunk, roles_chunk],
        )
        assert res.verifications
        cits = res.verifications[0].citations
        assert len(cits) == 2
        assert cits[0].rationale and cits[0].file_path in cits[0].rationale
        assert cits[1].rationale and cits[1].file_path in cits[1].rationale

        turn = {
            "turn_index": 0,
            "topic": "API Architecture",
            "question": "How do role endpoints query Supabase?",
            "candidate_answer": "The roles endpoints query Supabase from roles via GET.",
            "evaluation": res.model_dump(mode="json"),
        }
        report = DeterministicReportSynthesizer().synthesize_report(
            interview_id="int_similar",
            repo_id="org/shortlister",
            turns=[turn],
        )
        by_path = {hl.file_path: hl for hl in report.evidence_highlights}
        assert "app/api/role/route.ts" in by_path
        assert "app/api/roles/route.ts" in by_path
        assert "app/api/roles/route.ts" in by_path["app/api/roles/route.ts"].explanation
        assert "app/api/role/route.ts" not in by_path["app/api/roles/route.ts"].explanation

    def test_select_diverse_evidence_prevents_readme_and_import_flooding(self) -> None:
        pool = [
            QueryResult(
                chunk_id=f"readme_{i}",
                repo_id="org/shortlister",
                file_path="README.md",
                language="markdown",
                chunk_type="text_block",
                start_line=i * 40 + 1,
                end_line=(i + 1) * 40,
                content=f"Staged screening pipeline documentation block {i}",
                distance=0.1,
                score=0.95 - i * 0.01,
            )
            for i in range(5)
        ] + [
            QueryResult(
                chunk_id="imp_role",
                repo_id="org/shortlister",
                file_path="app/api/role/route.ts",
                language="typescript",
                chunk_type="module",
                start_line=1,
                end_line=3,
                content=(
                    'import { NextResponse } from "next/server";\n'
                    'import { supabase } from "@/lib/supabaseClient";'
                ),
                distance=0.15,
                score=0.91,
            ),
            QueryResult(
                chunk_id="fn_hardfilter",
                repo_id="org/shortlister",
                file_path="lib/hardFilter.ts",
                language="typescript",
                chunk_type="function",
                symbol_name="runHardFilter",
                start_line=1,
                end_line=16,
                content=(
                    "export function runHardFilter(skills: string[]) { return { passed: true }; }"
                ),
                distance=0.2,
                score=0.82,
            ),
            QueryResult(
                chunk_id="fn_eval",
                repo_id="org/shortlister",
                file_path="lib/evaluator.ts",
                language="typescript",
                chunk_type="function",
                symbol_name="evaluateCandidate",
                start_line=10,
                end_line=29,
                content="export async function evaluateCandidate(skills: string) { return {}; }",
                distance=0.22,
                score=0.80,
            ),
        ]
        selected = select_diverse_evidence(
            pool,
            query_text="How does `lib/hardFilter.ts` work with `lib/evaluator.ts`?",
            answer_text="In Stage 1 lib/hardFilter.ts filters skills before lib/evaluator.ts.",
            stage=InterviewStage.ENGINEERING_DECISIONS.value,
            max_results=5,
        )
        paths = [s.file_path for s in selected]
        assert "lib/hardFilter.ts" in paths[:2]
        assert "lib/evaluator.ts" in paths[:3]
        assert paths.count("README.md") <= 1


class TestSemanticCalibrationFeedbackAndCompatibility:
    """Verify calibration spread, keyword-stuffing rejection, coverage & report compatibility."""

    def setup_method(self) -> None:
        self.evaluator = FactCheckingEvaluator()

    def test_calibration_ranking_across_quality_tiers(self) -> None:
        chunk = ContextChunkRef(
            file_path="lib/hardFilter.ts",
            start_line=1,
            end_line=16,
            symbol_name="runHardFilter",
            content=(
                "export function runHardFilter(skills: string[], minSkillCount: number) {\n"
                "  if (skills.length < minSkillCount) return { passed: false };\n"
                "  return { passed: true };\n}"
            ),
            language="typescript",
        )
        q = (
            "How does `runHardFilter` in `lib/hardFilter.ts` validate applicant "
            "eligibility and invalid counts?"
        )
        rubric = EvaluationRubric(
            criteria=["Explain skill eligibility check", "Discuss failure output"]
        )

        res_idk = self.evaluator.evaluate(q, "I don't know.", [chunk], rubric=rubric)
        res_irrel = self.evaluator.evaluate(
            q,
            "CSS flexbox grid decouples navigation bar padding with smooth transitions.",
            [chunk],
            rubric=rubric,
        )
        res_concise = self.evaluator.evaluate(
            q,
            (
                "`runHardFilter` checks `skills.length < minSkillCount` and fails "
                "invalid counts by returning `passed: false`."
            ),
            [chunk],
            rubric=rubric,
        )
        res_partial = self.evaluator.evaluate(
            q,
            "The Stage 1 hard filter validates required skills before semantic embeddings.",
            [chunk],
            rubric=rubric,
        )
        assert res_irrel.overall_score <= 3.0
        assert res_idk.overall_score <= 3.5
        assert res_irrel.correctness is False
        assert res_idk.correctness is False
        assert res_idk.should_follow_up is True
        assert res_partial.overall_score > res_irrel.overall_score
        assert res_concise.overall_score >= 8.5
        assert res_concise.overall_score > res_partial.overall_score

    def test_documented_stage1_propagates_cleanly_without_follow_up_loop(self) -> None:
        bp = InterviewBlueprintGenerator().generate_from_profile(_sample_profile())
        memory = ConversationMemoryController.initialize(bp)

        readme = QueryResult(
            chunk_id="r1",
            repo_id="org/shortlister",
            file_path="README.md",
            language="markdown",
            chunk_type="text_block",
            start_line=1,
            end_line=30,
            content=(
                "Shortlister solves manual resume screening via staged AI shortlisting "
                "for recruiters."
            ),
            distance=0.1,
            score=0.92,
        )
        mock_ret = MagicMock(spec=RetrievalService)
        mock_ret.resolve_repo_id.return_value = "org/shortlister"
        mock_ret.search.return_value = SearchResponse(
            repo_id="org/shortlister", query="q", total_results=1, results=[readme]
        )
        pipeline = EvaluationPipeline(retrieval_service=mock_ret, evaluator=self.evaluator)
        rubric = EvaluationRubric(
            stage=InterviewStage.PROJECT_UNDERSTANDING.value,
            investigation_angle=InvestigationAngle.PURPOSE_AND_VALUE.value,
            applicable_dimensions=["technical_accuracy", "architectural_clarity"],
        )
        ev = pipeline.evaluate_turn(
            question="What challenges in recruitment workflows led you to build Shortlister?",
            candidate_answer=(
                "Manual resume screening takes too long and lacks consistency for recruiters, "
                "so Shortlister automates staged candidate shortlisting."
            ),
            repo_id="org/shortlister",
            rubric=rubric,
        )
        assert ev.grounded_in_evidence is False  # doc-only
        memory.record_turn_outcome(
            turn_index=0,
            question="What challenges led to Shortlister?",
            candidate_answer="Manual screening is slow for recruiters.",
            evaluation_data=ev.model_dump(mode="json"),
            stage=InterviewStage.PROJECT_UNDERSTANDING,
            concept_id="stage1_project_purpose",
            topic="Project Purpose & Problem Statement",
            angle=InvestigationAngle.PURPOSE_AND_VALUE.value,
            blueprint=bp,
        )
        rec = memory.coverage.get_record("stage1_project_purpose")
        assert rec is not None
        assert rec.understanding_status == UnderstandingStatus.CONCEPTUAL_ONLY
        assert rec.status == ConceptStatus.EXPLORED
        assert rec.grounding_assessment == "documented"
        assert memory.state.follow_up_queue == []

    def test_historical_checkpoint_and_inapplicable_dimension_report_rendering(self) -> None:
        # Legacy turn dict without 'applicable' or 'evidence_basis' fields must synthesize cleanly
        legacy_turn: dict[str, Any] = {
            "turn_index": 0,
            "topic": "Legacy Topic",
            "question": "Explain legacy flow",
            "candidate_answer": "Legacy uses SQLite.",
            "evaluation": {
                "overall_score": 7.5,
                "correctness": True,
                "dimensions": {
                    "technical_accuracy": {
                        "score": 4.0,
                        "rationale": "ok",
                        "strengths": [],
                        "gaps": [],
                    },
                    "implementation_depth": {
                        "score": 3.5,
                        "rationale": "ok",
                        "strengths": [],
                        "gaps": [],
                    },
                    "architectural_clarity": {
                        "score": 4.0,
                        "rationale": "ok",
                        "strengths": [],
                        "gaps": [],
                    },
                    "edge_case_awareness": {
                        "score": 3.5,
                        "rationale": "ok",
                        "strengths": [],
                        "gaps": [],
                    },
                },
            },
        }
        legacy_report = DeterministicReportSynthesizer().synthesize_report(
            "int_legacy", "org/repo", [legacy_turn]
        )
        assert len(legacy_report.dimensional_breakdown) == 4
        expected_app = set(legacy_report.turn_scorecards[0].applicable_dimensions)
        assert all(
            d.applicable is (d.dimension_name in expected_app)
            for d in legacy_report.dimensional_breakdown
        )
        assert legacy_report.overall_score == 7.5

        # New question-aware report excludes inapplicable dimensions from markdown scores
        ev_turn = self.evaluator.evaluate(
            question="What problem led you to build Shortlister?",
            candidate_answer=(
                "Manual resume screening is slow for recruiters, "
                "so Shortlister speeds up shortlisting."
            ),
            context_chunks=[
                ContextChunkRef(
                    file_path="README.md",
                    start_line=1,
                    end_line=20,
                    content="Shortlister solves manual resume screening for recruiters.",
                    language="markdown",
                )
            ],
        )
        new_turn = {
            "turn_index": 0,
            "topic": "Project Purpose",
            "question": "What problem led you to build Shortlister?",
            "candidate_answer": "Manual resume screening is slow for recruiters.",
            "evaluation": ev_turn.model_dump(mode="json"),
        }
        aware_report = DeterministicReportSynthesizer().synthesize_report(
            "int_aware", "org/shortlister", [new_turn]
        )
        dim_map = {d.dimension_name: d for d in aware_report.dimensional_breakdown}
        assert dim_map["implementation_depth"].applicable is False
        assert dim_map["edge_case_awareness"].applicable is False
        md = export_report_to_markdown(aware_report)
        assert "Not applicable to asked questions" in md
