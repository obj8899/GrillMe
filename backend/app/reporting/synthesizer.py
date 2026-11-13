"""Report synthesis engine for GrillMe post-interview performance analysis.

Transforms multi-turn interview states and Phase 4 fact-checking evaluations
into comprehensive, evidence-grounded performance reports.
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any, Literal

from backend.app.evaluation.models import (
    ClaimVerdict,
    DiscrepancySeverity,
    EvidenceCitation,
)
from backend.app.interview.state import now_iso
from backend.app.reporting.models import (
    ComprehensiveReport,
    DimensionSummary,
    DiscrepancyExplanation,
    EvidenceHighlight,
    PerformanceBand,
    RetryPracticeQuestion,
    TopicPerformance,
    TurnScorecard,
)

# Canonical 4-dimension specification from Phase 4 roadmap
CANONICAL_DIMENSIONS: list[tuple[str, str]] = [
    ("technical_accuracy", "Technical Accuracy"),
    ("implementation_depth", "Implementation Depth"),
    ("architectural_clarity", "Architectural Clarity"),
    ("edge_case_awareness", "Edge Case Awareness"),
]

PASSING_TOPIC_THRESHOLD = 7.0


class BaseReportSynthesizer(ABC):
    """Abstract base class for synthesizing post-interview reports."""

    @abstractmethod
    def synthesize_report(
        self,
        interview_id: str,
        repo_id: str,
        turns: list[dict[str, Any]],
        candidate_id: str | None = None,
        created_at: str | None = None,
        completed_at: str | None = None,
    ) -> ComprehensiveReport:
        """Synthesize a comprehensive report from completed interview turns."""
        raise NotImplementedError

    def synthesize_from_state(
        self, state: Mapping[str, Any] | dict[str, Any]
    ) -> ComprehensiveReport:
        """Convenience adapter to synthesize directly from an InterviewState dictionary."""
        return self.synthesize_report(
            interview_id=str(state.get("interview_id", "unknown_interview")),
            repo_id=str(state.get("repo_id", "unknown_repo")),
            turns=state.get("turns", []),
            candidate_id=state.get("candidate_id"),
            created_at=state.get("created_at"),
            completed_at=state.get("updated_at"),
        )


class DeterministicReportSynthesizer(BaseReportSynthesizer):
    """Deterministic implementation of interview performance report synthesis.

    Aggregates multi-turn evaluation rubrics, computes mathematically consistent
    overall and per-topic scores, extracts ground-truth code evidence without
    hallucination, and generates targeted study recommendations and retry questions.
    """

    def synthesize_report(
        self,
        interview_id: str,
        repo_id: str,
        turns: list[dict[str, Any]],
        candidate_id: str | None = None,
        created_at: str | None = None,
        completed_at: str | None = None,
    ) -> ComprehensiveReport:
        """Synthesize a complete ComprehensiveReport from evaluated interview turns."""
        now_ts = now_iso()
        c_at = created_at or (turns[0].get("created_at") if turns else now_ts) or now_ts
        comp_at = completed_at or (turns[-1].get("answered_at") if turns else now_ts) or now_ts

        if not turns:
            return self._build_empty_report(
                interview_id=interview_id,
                repo_id=repo_id,
                candidate_id=candidate_id,
                created_at=c_at,
                completed_at=comp_at,
            )

        # 1. Scorecard and Turn-Level Aggregation
        turn_scores: list[float] = []
        turn_scorecards: list[TurnScorecard] = []
        topic_turns: dict[str, list[dict[str, Any]]] = {}

        for idx, turn in enumerate(turns):
            turn_idx = turn.get("turn_index", idx)
            topic = str(turn.get("topic") or "General").strip() or "General"
            raw_q = str(turn.get("question") or "").strip()
            question = raw_q or f"Question for turn #{turn_idx + 1}"
            raw_answer = str(turn.get("candidate_answer") or "").strip()
            is_follow_up = bool(turn.get("is_follow_up", False))

            eval_data = turn.get("evaluation") or {}
            score = self._extract_turn_score(eval_data)
            turn_scores.append(score)

            correctness = bool(eval_data.get("correctness", score >= 5.0))
            strengths = [str(s) for s in eval_data.get("strengths", []) if s]
            weaknesses = [str(w) for w in eval_data.get("weaknesses", []) if w]

            # Truncate answer for scorecard preview if necessary
            if raw_answer:
                excerpt = raw_answer[:300] + ("..." if len(raw_answer) > 300 else "")
            else:
                excerpt = "(No candidate answer recorded)"

            scorecard = TurnScorecard(
                turn_index=turn_idx,
                topic=topic,
                question=question,
                candidate_answer_excerpt=excerpt,
                overall_score=score,
                correctness=correctness,
                is_follow_up=is_follow_up,
                key_strengths=strengths,
                key_gaps=weaknesses,
            )
            turn_scorecards.append(scorecard)

            if topic not in topic_turns:
                topic_turns[topic] = []
            topic_turns[topic].append(turn)

        # 2. Overall Scoring (Phase 3 arithmetic mean, rounded to 2 decimal places)
        overall_score = round(sum(turn_scores) / len(turn_scores), 2)
        overall_score = max(0.0, min(10.0, overall_score))
        performance_band = PerformanceBand.from_score(overall_score)

        # 3. Canonical 4-Dimension Breakdown
        dimensional_breakdown = self._aggregate_dimensions(turns)

        # 4. Topic Performance Aggregation
        topic_breakdowns, weak_topics, strong_topics = self._aggregate_topics(topic_turns)

        # 5. Evidence Highlights (from verified claims & citations)
        evidence_highlights = self._extract_evidence_highlights(turns)

        # 6. Discrepancy Explanations (from detected contradictions)
        discrepancy_explanations = self._extract_discrepancy_explanations(turns)

        # 7. Targeted Retry Practice Questions
        retry_questions = self._generate_retry_questions(
            repo_id=repo_id,
            weak_topics=weak_topics,
            discrepancies=discrepancy_explanations,
        )

        # 8. Holistic Executive Summary & Actionable Recommendations
        key_strengths, critical_growth_areas = self._aggregate_strengths_and_gaps(
            turns=turns,
            topic_breakdowns=topic_breakdowns,
            discrepancies=discrepancy_explanations,
        )

        executive_summary = self._build_executive_summary(
            repo_id=repo_id,
            total_turns=len(turns),
            overall_score=overall_score,
            band=performance_band,
            strong_topics=strong_topics,
            weak_topics=weak_topics,
            discrepancies_count=len(discrepancy_explanations),
        )

        recommendations = self._build_actionable_recommendations(
            weak_topics=weak_topics,
            discrepancies=discrepancy_explanations,
            growth_areas=critical_growth_areas,
        )

        return ComprehensiveReport(
            interview_id=interview_id,
            repo_id=repo_id,
            candidate_id=candidate_id,
            created_at=c_at,
            completed_at=comp_at,
            total_turns=len(turns),
            overall_score=overall_score,
            performance_band=performance_band,
            executive_summary=executive_summary,
            key_strengths=key_strengths,
            critical_growth_areas=critical_growth_areas,
            dimensional_breakdown=dimensional_breakdown,
            topic_breakdowns=topic_breakdowns,
            weak_topics=weak_topics,
            strong_topics=strong_topics,
            evidence_highlights=evidence_highlights,
            discrepancy_explanations=discrepancy_explanations,
            retry_questions=retry_questions,
            actionable_recommendations=recommendations,
            turn_scorecards=turn_scorecards,
        )

    # -----------------------------------------------------------------------
    # Internal Aggregation Helpers
    # -----------------------------------------------------------------------

    def _extract_turn_score(self, eval_data: dict[str, Any]) -> float:
        """Extract turn score supporting both Phase 4 and legacy Phase 3 contracts."""
        score = eval_data.get("overall_score")
        if score is None:
            score = eval_data.get("overall_turn_score", 0.0)
        try:
            val = float(score)
            return max(0.0, min(10.0, round(val, 2)))
        except (ValueError, TypeError):
            return 0.0

    def _aggregate_dimensions(
        self, turns: list[dict[str, Any]]
    ) -> list[DimensionSummary]:
        """Aggregate 4 canonical Phase 4 rubric dimensions across all evaluated turns."""
        dim_scores: dict[str, list[float]] = {key: [] for key, _ in CANONICAL_DIMENSIONS}
        dim_strengths: dict[str, list[str]] = {key: [] for key, _ in CANONICAL_DIMENSIONS}
        dim_gaps: dict[str, list[str]] = {key: [] for key, _ in CANONICAL_DIMENSIONS}

        for turn in turns:
            eval_data = turn.get("evaluation") or {}
            dims = eval_data.get("dimensions")

            if isinstance(dims, dict):
                for key, _ in CANONICAL_DIMENSIONS:
                    d_data = dims.get(key)
                    if isinstance(d_data, dict):
                        raw_score = d_data.get("score")
                        if isinstance(raw_score, (int, float)):
                            dim_scores[key].append(float(raw_score))
                        for s in d_data.get("strengths", []):
                            if s and s not in dim_strengths[key]:
                                dim_strengths[key].append(str(s))
                        for g in d_data.get("gaps", []):
                            if g and g not in dim_gaps[key]:
                                dim_gaps[key].append(str(g))
            else:
                # Graceful fallback when turn evaluation lacks 4-dimension breakdown
                turn_overall = self._extract_turn_score(eval_data)
                scaled_score = max(1.0, min(5.0, round(turn_overall / 2.0, 1)))

                legacy_acc = eval_data.get("technical_accuracy")
                legacy_ground = eval_data.get("codebase_grounding")
                legacy_depth = eval_data.get("reasoning_and_depth")

                dim_scores["technical_accuracy"].append(
                    float(legacy_acc) / 2.0 if isinstance(legacy_acc, (int, float))
                    else scaled_score
                )
                dim_scores["implementation_depth"].append(
                    float(legacy_ground) / 2.0 if isinstance(legacy_ground, (int, float))
                    else scaled_score
                )
                dim_scores["architectural_clarity"].append(
                    float(legacy_depth) / 2.0 if isinstance(legacy_depth, (int, float))
                    else scaled_score
                )
                dim_scores["edge_case_awareness"].append(scaled_score)

        summaries: list[DimensionSummary] = []
        for key, display_name in CANONICAL_DIMENSIONS:
            scores = dim_scores[key]
            avg_1_5 = round(sum(scores) / len(scores), 2) if scores else 3.0
            avg_1_5 = max(1.0, min(5.0, avg_1_5))
            ten_scale = round(avg_1_5 * 2.0, 1)

            t_count = len(scores)
            turn_suffix = "s" if t_count != 1 else ""
            rationale = (
                f"{display_name}: evaluated at {avg_1_5:.1f}/5.0 "
                f"({ten_scale:.1f}/10.0 across {t_count} turn{turn_suffix})."
            )

            summaries.append(
                DimensionSummary(
                    dimension_name=key,
                    average_score=avg_1_5,
                    ten_scale_score=ten_scale,
                    top_strengths=dim_strengths[key][:4],
                    common_gaps=dim_gaps[key][:4],
                    rationale_summary=rationale,
                )
            )

        return summaries

    def _aggregate_topics(
        self, topic_turns: dict[str, list[dict[str, Any]]]
    ) -> tuple[list[TopicPerformance], list[str], list[str]]:
        """Aggregate performance by architectural topic, applying 7.0 passing threshold."""
        topic_breakdowns: list[TopicPerformance] = []
        weak_topics: list[str] = []
        strong_topics: list[str] = []

        # Sort topics alphabetically for strict determinism
        for topic_name in sorted(topic_turns.keys()):
            t_list = topic_turns[topic_name]
            scores: list[float] = []
            strengths: list[str] = []
            weaknesses: list[str] = []
            questions: list[str] = []

            for turn in t_list:
                eval_data = turn.get("evaluation") or {}
                s = self._extract_turn_score(eval_data)
                scores.append(s)

                q_text = str(turn.get("question") or "").strip()
                if q_text and q_text not in questions:
                    questions.append(q_text)

                for st in eval_data.get("strengths", []):
                    if st and st not in strengths:
                        strengths.append(str(st))

                for wk in eval_data.get("weaknesses", []):
                    if wk and wk not in weaknesses:
                        weaknesses.append(str(wk))

            avg = round(sum(scores) / len(scores), 2) if scores else 0.0
            avg = max(0.0, min(10.0, avg))
            status: Literal["proficient", "needs_improvement"] = (
                "proficient" if avg >= PASSING_TOPIC_THRESHOLD else "needs_improvement"
            )

            if avg >= PASSING_TOPIC_THRESHOLD:
                if topic_name not in strong_topics:
                    strong_topics.append(topic_name)
            else:
                if topic_name not in weak_topics:
                    weak_topics.append(topic_name)

            topic_breakdowns.append(
                TopicPerformance(
                    topic_name=topic_name,
                    turns_count=len(t_list),
                    average_score=avg,
                    status=status,
                    strengths=strengths[:4],
                    weaknesses=weaknesses[:4],
                    questions_asked=questions,
                )
            )

        return topic_breakdowns, weak_topics, strong_topics

    def _extract_evidence_highlights(
        self, turns: list[dict[str, Any]]
    ) -> list[EvidenceHighlight]:
        """Extract verified code citations and quotes from turn evaluations without fabrication."""
        highlights: list[EvidenceHighlight] = []
        seen_keys: set[str] = set()

        for turn in turns:
            eval_data = turn.get("evaluation") or {}
            verifications = eval_data.get("verifications") or []

            # Map claim_id to original candidate statement / quote
            claims_map: dict[str, str] = {}
            for cl in eval_data.get("claims") or []:
                if isinstance(cl, dict):
                    c_id = cl.get("claim_id")
                    stmt = cl.get("statement") or cl.get("quote")
                    if c_id and stmt:
                        claims_map[str(c_id)] = str(stmt).strip()
                elif hasattr(cl, "claim_id") and hasattr(cl, "statement"):
                    stmt = getattr(cl, "statement", None) or getattr(cl, "quote", None)
                    if cl.claim_id and stmt:
                        claims_map[str(cl.claim_id)] = str(stmt).strip()

            for v in verifications:
                if not isinstance(v, dict):
                    continue
                verdict_str = v.get("verdict", "unverified_insufficient_evidence")
                try:
                    verdict = ClaimVerdict(verdict_str)
                except ValueError:
                    verdict = ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE

                # Omit unverified claims lacking evidence from positive highlights
                if verdict == ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE:
                    continue

                citations = v.get("citations") or []
                reasoning = str(v.get("reasoning") or "").strip()
                v_claim_id = str(v.get("claim_id") or "")
                matched_quote = claims_map.get(v_claim_id)

                for cit in citations:
                    c_dict = cit if isinstance(cit, dict) else (
                        cit.model_dump() if hasattr(cit, "model_dump") else {}
                    )
                    f_path = str(c_dict.get("file_path") or "").strip()
                    if not f_path or f_path == "unknown":
                        continue

                    s_line = c_dict.get("start_line")
                    e_line = c_dict.get("end_line")
                    sym = c_dict.get("symbol_name")
                    snippet = c_dict.get("snippet")

                    dedup_key = f"{f_path}:{s_line}:{e_line}:{reasoning[:30]}"
                    if dedup_key in seen_keys:
                        continue
                    seen_keys.add(dedup_key)

                    fallback_claim = reasoning[:120] if reasoning else f"Observation in {f_path}"
                    claim_str = matched_quote or fallback_claim
                    highlights.append(
                        EvidenceHighlight(
                            claim_quote=claim_str,
                            verdict=verdict,
                            file_path=f_path,
                            start_line=s_line,
                            end_line=e_line,
                            symbol_name=sym,
                            snippet=snippet,
                            explanation=reasoning or f"Codebase verification in {f_path}",
                        )
                    )

        return highlights

    def _extract_discrepancy_explanations(
        self, turns: list[dict[str, Any]]
    ) -> list[DiscrepancyExplanation]:
        """Extract factual codebase contradictions detected during the interview."""
        explanations: list[DiscrepancyExplanation] = []
        seen_ids: set[str] = set()

        for turn in turns:
            topic = str(turn.get("topic") or "General").strip()
            eval_data = turn.get("evaluation") or {}
            discrepancies = eval_data.get("discrepancies") or []

            for disc in discrepancies:
                d_dict = disc if isinstance(disc, dict) else (
                    disc.model_dump() if hasattr(disc, "model_dump") else {}
                )
                disc_id = str(d_dict.get("discrepancy_id") or "")
                if disc_id and disc_id in seen_ids:
                    continue
                if disc_id:
                    seen_ids.add(disc_id)

                claimed = str(d_dict.get("claimed_assertion") or "").strip()
                actual = str(d_dict.get("actual_codebase_behavior") or "").strip()
                explanation = str(d_dict.get("explanation") or "").strip()
                raw_sev = str(d_dict.get("severity") or "moderate").lower()
                try:
                    sev = DiscrepancySeverity(raw_sev)
                except ValueError:
                    sev = DiscrepancySeverity.MODERATE

                # Extract first citation if present
                raw_cits = d_dict.get("evidence_citations") or []
                citation_obj: EvidenceCitation
                if raw_cits and isinstance(raw_cits[0], dict):
                    citation_obj = EvidenceCitation.from_dict(raw_cits[0])
                elif raw_cits and isinstance(raw_cits[0], EvidenceCitation):
                    citation_obj = raw_cits[0]
                else:
                    citation_obj = EvidenceCitation(file_path="unknown")

                f_display = (
                    f"`{citation_obj.file_path}`"
                    if citation_obj.file_path != "unknown"
                    else "the relevant source file"
                )
                remediation = (
                    f"Study {f_display} to review how the codebase implements this component."
                )

                explanations.append(
                    DiscrepancyExplanation(
                        topic=topic,
                        candidate_assertion=claimed or "Unspecified claim",
                        codebase_reality=actual or "Alternative implementation in repository",
                        citation=citation_obj,
                        severity=sev,
                        conceptual_explanation=(
                            explanation or "Contradiction against repository code"
                        ),
                        remediation_advice=remediation,
                    )
                )

        return explanations

    def _generate_retry_questions(
        self,
        repo_id: str,
        weak_topics: list[str],
        discrepancies: list[DiscrepancyExplanation],
    ) -> list[RetryPracticeQuestion]:
        """Generate targeted practice questions addressing weak topics and discrepancies."""
        questions: list[RetryPracticeQuestion] = []
        q_idx = 1

        # Priority 1: Address detected codebase discrepancies
        for disc in discrepancies:
            ref_file = (
                disc.citation.file_path
                if disc.citation and disc.citation.file_path != "unknown"
                else None
            )

            diff_level = (
                "medium" if disc.severity == DiscrepancySeverity.MODERATE else "senior"
            )
            c_desc = f"`{ref_file}`" if ref_file else "the source code"
            questions.append(
                RetryPracticeQuestion(
                    question_id=f"retry_{q_idx}",
                    topic=disc.topic,
                    target_weakness=(
                        f"Codebase discrepancy: {disc.candidate_assertion[:80]}"
                    ),
                    prompt=(
                        f"In repository '{repo_id}', explain the concrete implementation of "
                        f"{disc.topic}. Specifically clarify how the component behaves "
                        f"in practice: '{disc.codebase_reality}'."
                    ),
                    difficulty=diff_level,
                    hint=(
                        f"Review {c_desc}. "
                        f"Notice how {disc.codebase_reality} operates."
                    ),
                    code_reference_file=ref_file,
                )
            )
            q_idx += 1

        # Priority 2: Address weak topics that lacked direct discrepancies
        covered_topics = {disc.topic for disc in discrepancies}
        for topic in weak_topics:
            if topic in covered_topics:
                continue
            questions.append(
                RetryPracticeQuestion(
                    question_id=f"retry_{q_idx}",
                    topic=topic,
                    target_weakness=f"Knowledge gaps and shallow answers in {topic}",
                    prompt=(
                        f"Deepen your architectural explanation of '{topic}' in '{repo_id}'. "
                        "What are its primary responsibilities, boundaries, and failure modes?"
                    ),
                    difficulty="medium",
                    hint=(
                        f"Focus on the data flow and integration patterns used for {topic}."
                    ),
                    code_reference_file=None,
                )
            )
            q_idx += 1

        return questions

    def _aggregate_strengths_and_gaps(
        self,
        turns: list[dict[str, Any]],
        topic_breakdowns: list[TopicPerformance],
        discrepancies: list[DiscrepancyExplanation],
    ) -> tuple[list[str], list[str]]:
        """Consolidate high-signal technical strengths and growth areas."""
        strengths: list[str] = []
        gaps: list[str] = []

        # From topics
        for tb in topic_breakdowns:
            if tb.status == "proficient":
                strengths.append(
                    f"Strong mastery of {tb.topic_name} (scored {tb.average_score:.1f}/10)"
                )
            else:
                gaps.append(
                    f"Needs improvement in {tb.topic_name} (scored {tb.average_score:.1f}/10)"
                )

        # From turn evaluations
        for turn in turns:
            ev = turn.get("evaluation") or {}
            for s in ev.get("strengths", []):
                if s and s not in strengths and len(strengths) < 5:
                    strengths.append(str(s))
            for w in ev.get("weaknesses", []):
                if w and w not in gaps and len(gaps) < 5:
                    gaps.append(str(w))

        # From discrepancies
        for d in discrepancies:
            gap_desc = (
                f"Contradicted codebase reality in {d.topic}: {d.candidate_assertion}"
            )
            if gap_desc not in gaps and len(gaps) < 6:
                gaps.append(gap_desc)

        if not strengths:
            strengths.append(
                "Engaged with interview questions and attempted technical explanations."
            )
        if not gaps:
            gaps.append(
                "Continue deepening knowledge across advanced failure modes and edge cases."
            )

        return strengths[:5], gaps[:5]

    def _build_executive_summary(
        self,
        repo_id: str,
        total_turns: int,
        overall_score: float,
        band: PerformanceBand,
        strong_topics: list[str],
        weak_topics: list[str],
        discrepancies_count: int,
    ) -> str:
        """Construct a high-signal narrative summary based on performance band and scores."""
        strong_str = (
            f"Proficiencies were demonstrated in {', '.join(strong_topics)}."
            if strong_topics else ""
        )
        weak_str = (
            f"Key areas requiring practice include {', '.join(weak_topics)}."
            if weak_topics else ""
        )
        t_suffix = "s" if total_turns != 1 else ""
        disc_suffix = "s were" if discrepancies_count != 1 else " was"
        disc_str = (
            f" {discrepancies_count} codebase contradiction{disc_suffix} "
            "detected against repository implementation."
            if discrepancies_count > 0 else ""
        )

        if band == PerformanceBand.EXCEPTIONAL:
            return (
                f"Candidate demonstrated exceptional architectural mastery and rigorous "
                f"codebase grounding for repository '{repo_id}' across {total_turns} evaluated "
                f"turn{t_suffix}. Overall score: {overall_score:.1f}/10 "
                f"({band.value.capitalize()}). {strong_str}{disc_str}"
            ).strip()
        elif band == PerformanceBand.PROFICIENT:
            return (
                f"Candidate exhibited solid technical proficiency and good familiarity with "
                f"'{repo_id}' across {total_turns} turn{t_suffix}, achieving "
                f"{overall_score:.1f}/10 ({band.value.capitalize()}). "
                f"{strong_str} {weak_str}{disc_str}"
            ).strip()
        elif band == PerformanceBand.DEVELOPING:
            return (
                f"Candidate showed developing conceptual understanding of '{repo_id}' "
                f"({overall_score:.1f}/10, {band.value.capitalize()}), but demonstrated "
                f"noticeable gaps in implementation depth and codebase precision. "
                f"{weak_str}{disc_str}"
            ).strip()
        else:
            return (
                f"Candidate struggled to articulate the architecture and mechanics of "
                f"'{repo_id}', scoring {overall_score:.1f}/10 ({band.value.capitalize()}). "
                f"{weak_str}{disc_str}"
            ).strip()

    def _build_actionable_recommendations(
        self,
        weak_topics: list[str],
        discrepancies: list[DiscrepancyExplanation],
        growth_areas: list[str],
    ) -> list[str]:
        """Generate concrete self-study recommendations and coding practice steps."""
        recs: list[str] = []

        for d in discrepancies:
            if d.citation and d.citation.file_path != "unknown":
                recs.append(
                    f"Review `{d.citation.file_path}` to clarify {d.topic} functionality."
                )

        for t in weak_topics:
            recs.append(
                f"Conduct a code-trace of the {t} module and document its primary data flow."
            )

        for g in growth_areas:
            if len(recs) < 5:
                recs.append(f"Address identified growth area: {g}")

        if not recs:
            recs = [
                "Maintain codebase mastery across new features and dependencies.",
                "Review edge case handling and concurrency patterns in core modules.",
            ]

        return recs[:5]

    def _build_empty_report(
        self,
        interview_id: str,
        repo_id: str,
        candidate_id: str | None,
        created_at: str,
        completed_at: str,
    ) -> ComprehensiveReport:
        """Construct a safe default report when no turns were completed."""
        return ComprehensiveReport(
            interview_id=interview_id,
            repo_id=repo_id,
            candidate_id=candidate_id,
            created_at=created_at,
            completed_at=completed_at,
            total_turns=0,
            overall_score=0.0,
            performance_band=PerformanceBand.NEEDS_WORK,
            executive_summary=(
                f"No evaluated interview turns recorded for repository '{repo_id}'. "
                "Unable to synthesize performance metrics."
            ),
            key_strengths=[],
            critical_growth_areas=["No interview turns completed."],
            dimensional_breakdown=[],
            topic_breakdowns=[],
            weak_topics=[],
            strong_topics=[],
            evidence_highlights=[],
            discrepancy_explanations=[],
            retry_questions=[],
            actionable_recommendations=[
                "Complete an interview session to generate performance data."
            ],
            turn_scorecards=[],
        )


class MockReportSynthesizer(DeterministicReportSynthesizer):
    """Mock synthesizer for testing and deterministic baseline simulations."""

    def __init__(self, override_report: ComprehensiveReport | None = None) -> None:
        self.override_report = override_report

    def synthesize_report(
        self,
        interview_id: str,
        repo_id: str,
        turns: list[dict[str, Any]],
        candidate_id: str | None = None,
        created_at: str | None = None,
        completed_at: str | None = None,
    ) -> ComprehensiveReport:
        """Return preset override report if supplied, otherwise delegate to deterministic logic."""
        if self.override_report is not None:
            return self.override_report
        return super().synthesize_report(
            interview_id=interview_id,
            repo_id=repo_id,
            turns=turns,
            candidate_id=candidate_id,
            created_at=created_at,
            completed_at=completed_at,
        )
