"""Report synthesis engine for GrillMe post-interview performance analysis.

Transforms multi-turn interview states, Phase 4/8B fact-checking evaluations,
and Phase 7C/7D blueprint & memory records into comprehensive, evidence-grounded
personalized technical coaching reports without altering frozen deterministic scores.
"""

import re
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any, Literal

from backend.app.evaluation.evaluator import (
    has_unverified_performance_metric,
    is_conversational_filler,
    is_metric_literally_in_chunks,
    split_performance_metric_clauses,
)
from backend.app.evaluation.models import (
    ClaimVerdict,
    DiscrepancySeverity,
    EvidenceBasis,
    EvidenceCitation,
)
from backend.app.intelligence.blueprint import HYBRID_STAGE_ORDER, InterviewStage
from backend.app.interview.engine.models import ContextChunkRef, infer_question_dimension_policy
from backend.app.interview.state import now_iso
from backend.app.rag.evidence_selection import (
    extract_mentioned_file_paths,
    is_import_only_chunk,
)
from backend.app.reporting.models import (
    ClaimReviewItem,
    ComprehensiveReport,
    ConceptFinding,
    DimensionSummary,
    DiscrepancyExplanation,
    EvidenceHighlight,
    ExecutiveAssessment,
    InterviewCoverageAnalysis,
    PerformanceBand,
    RetryPracticeQuestion,
    RevisionRoadmapItem,
    StageCoverageSummary,
    SuggestedAnswerOutline,
    TopicPerformance,
    TurnScorecard,
)
from backend.app.reporting.prompts import sanitize_untrusted_text

# Canonical 4-dimension specification from Phase 4/8B
CANONICAL_DIMENSIONS: list[tuple[str, str]] = [
    ("technical_accuracy", "Technical Accuracy"),
    ("implementation_depth", "Implementation Depth"),
    ("architectural_clarity", "Architectural Clarity"),
    ("edge_case_awareness", "Edge Case Awareness"),
]

DIMENSION_LABELS: dict[str, str] = dict(CANONICAL_DIMENSIONS)

STAGE_DISPLAY_LABELS: dict[str, str] = {
    stage.value: stage.display_title for stage in HYBRID_STAGE_ORDER
}

PASSING_TOPIC_THRESHOLD = 7.0

_INTERNAL_ID_RE = re.compile(
    r"\b(?:stage[1-5]_[a-z0-9_]+|stage_[1-5]_[a-z0-9_]+|opp_[a-z0-9_]+)\b",
    re.IGNORECASE,
)

# Generic pre-8B boilerplate weaknesses that penalize unasked dimensions
_IRRELEVANT_IMPL_PATTERNS = (
    "internal state transitions",
    "code-level implementation details",
    "specific algorithms or data structures",
)
_IRRELEVANT_EDGE_PATTERNS = (
    "edge-case failures, invalid inputs, and timeouts",
    "edge cases, error handling, or invalid inputs",
    "did not discuss error handling",
    "error handling, timeouts, or invalid inputs",
    "invalid inputs, and timeouts",
    "timeouts and error recovery",
)
_IRRELEVANT_ARCH_PATTERNS = ("architectural trade-offs more explicitly",)

_DOC_PATH_SUFFIXES = (".md", ".rst", ".txt", "readme", "docs/")
_INSTRUCTION_PREFIX_RE = re.compile(
    r"^(?:describe|explain|discuss|articulate|identify|trace|walk(?:\s+through)?|compare|"
    r"outline|verify|state|focus(?:\s+on)?|clarify|contrast|probe|demonstrate|connect|"
    r"assess|investigate|explore|evaluate|review|analyze|examine|inspect|check|"
    r"understand|learn|study|ensure|make\s+sure|cover|address|detail|show|provide|"
    r"list|summarize|prepare)\b",
    re.IGNORECASE,
)
_EVALUATOR_STRENGTH_PREFIX_RE = re.compile(
    r"^(?:considered|explained|demonstrated|addressed|referenced|grounded|articulated|"
    r"provided|identified|matched|verified|factual|logical|solid|sound|clear|clearly|"
    r"effective|accurately|strong|good|thorough|comprehensive|well[\s-])\b",
    re.IGNORECASE,
)
_BEHAVIORAL_CLAIM_RE = re.compile(
    r"\b(?:handles?|manages?|displays?|retrieves?|stores?|writes?|reads?|persists?|"
    r"validates?|processes?|evaluates?|filters?|computes?|executes?|orchestrates?|"
    r"interacts?|renders?|exposes?|returns?|enforces?|separates?|routes?|ranks?)\b",
    re.IGNORECASE,
)


def _looks_like_instruction_prompt(text: str) -> bool:
    """Return True if text is phrased as an interviewer objective rather than an answer."""
    cleaned = (text or "").strip()
    if not cleaned:
        return True
    return bool(_INSTRUCTION_PREFIX_RE.match(cleaned))


def _looks_like_evaluator_commentary(text: str) -> bool:
    """Return True if text reads like rubric/evaluator praise rather than a technical answer."""
    cleaned = (text or "").strip()
    if not cleaned:
        return True
    return bool(_EVALUATOR_STRENGTH_PREFIX_RE.match(cleaned))


def _token_overlap_ratio(a: str, b: str) -> float:
    """Compute fraction of tokens in ``a`` that appear in ``b``."""
    toks_a = set(re.findall(r"[a-z0-9_]{3,}", (a or "").lower()))
    toks_b = set(re.findall(r"[a-z0-9_]{3,}", (b or "").lower()))
    if not toks_a:
        return 0.0
    return len(toks_a & toks_b) / len(toks_a)


def _passes_illustrative_answer_gate(
    candidate_statements: list[str],
    *,
    raw_answer: str,
    is_purpose_question: bool,
    has_substantive_evidence: bool,
    has_blueprint_purpose: bool,
    has_discrepancy: bool,
) -> bool:
    """Strict gate ensuring illustrative example answers are genuine, grounded, and useful."""
    if not candidate_statements:
        return False
    if not (
        has_substantive_evidence
        or has_discrepancy
        or (is_purpose_question and has_blueprint_purpose)
    ):
        return False
    joined = " ".join(s.strip() for s in candidate_statements if s and s.strip())
    if len(joined.split()) < 8:
        return False
    for st in candidate_statements:
        if _looks_like_instruction_prompt(st) or _looks_like_evaluator_commentary(st):
            return False
        if has_unverified_performance_metric(st):
            return False
    # Reject echoing the candidate's own answer back (including typos or partial explanations)
    if raw_answer and _token_overlap_ratio(joined, raw_answer) > 0.65:
        return False
    return True


def _citations_are_all_import_only(
    citations: list[Any],
    turn_chunks: list[dict[str, Any]] | None = None,
) -> bool:
    """Return True when non-empty citations resolve exclusively to import-only stubs."""
    if not citations:
        return False
    chunk_lookup: dict[tuple[str, Any, Any], dict[str, Any]] = {}
    for ch in turn_chunks or []:
        if isinstance(ch, dict):
            fp = str(ch.get("file_path") or "").replace("\\", "/").lstrip("./").lower()
            chunk_lookup[(fp, ch.get("start_line"), ch.get("end_line"))] = ch

    checked = 0
    for cit in citations:
        c_dict = (
            cit
            if isinstance(cit, dict)
            else (cit.model_dump() if hasattr(cit, "model_dump") else {})
        )
        fp = str(c_dict.get("file_path") or "").strip()
        if not fp or fp == "unknown":
            continue
        sym = c_dict.get("symbol_name")
        snippet = str(c_dict.get("snippet") or "").strip()
        if not snippet:
            key = (
                fp.replace("\\", "/").lstrip("./").lower(),
                c_dict.get("start_line"),
                c_dict.get("end_line"),
            )
            matched_ch = chunk_lookup.get(key)
            if matched_ch:
                snippet = str(matched_ch.get("content") or "").strip()
                if not sym:
                    sym = matched_ch.get("symbol_name")
        if not snippet:
            # Cannot verify import-only without snippet content
            return False
        checked += 1
        if not is_import_only_chunk(snippet, symbol_name=sym, file_path=fp):
            return False
    return checked > 0


def _citations_to_chunk_refs(citations: list[Any]) -> list[ContextChunkRef]:
    """Convert raw citation dicts/models to ContextChunkRef objects for literal metric checks."""
    refs: list[ContextChunkRef] = []
    for cit in citations:
        c_dict = (
            cit
            if isinstance(cit, dict)
            else (cit.model_dump() if hasattr(cit, "model_dump") else {})
        )
        fp = str(c_dict.get("file_path") or "").strip()
        if not fp or fp == "unknown":
            continue
        refs.append(
            ContextChunkRef(
                file_path=fp,
                start_line=c_dict.get("start_line"),
                end_line=c_dict.get("end_line"),
                symbol_name=c_dict.get("symbol_name"),
                content=str(c_dict.get("snippet") or ""),
            )
        )
    return refs


def _clean_prose(text: str) -> str:
    """Neutralize prompt injection tokens and strip accidental internal blueprint IDs."""
    cleaned = sanitize_untrusted_text(text.strip())
    cleaned = _INTERNAL_ID_RE.sub("the target component", cleaned)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def _format_citation_ref(cit: dict[str, Any] | EvidenceCitation) -> str | None:
    """Format a verified repository citation cleanly without exposing internal IDs."""
    if isinstance(cit, EvidenceCitation):
        f_path = cit.file_path.strip()
        s_line = cit.start_line
        e_line = cit.end_line
        sym = cit.symbol_name
    else:
        f_path = str(cit.get("file_path") or "").strip()
        s_line = cit.get("start_line")
        e_line = cit.get("end_line")
        sym = cit.get("symbol_name")

    if not f_path or f_path == "unknown":
        return None

    loc = f"`{f_path}`"
    if isinstance(s_line, int) and isinstance(e_line, int):
        loc += f" (lines {s_line}-{e_line})"
    elif isinstance(s_line, int):
        loc += f" (line {s_line})"
    if sym:
        loc += f" [`{sym}`]"
    return loc


def _stage_label(stage_value: str | None) -> str:
    """Translate an internal InterviewStage slug into candidate-friendly prose."""
    if not stage_value:
        return "Project Exploration"
    key = stage_value.strip()
    if key in STAGE_DISPLAY_LABELS:
        return STAGE_DISPLAY_LABELS[key]
    return key.replace("_", " ").title()


def _dedup_preserve_order(items: list[str], limit: int | None = None) -> list[str]:
    """Deduplicate non-empty strings while preserving original ordering."""
    seen: set[str] = set()
    result: list[str] = []
    for raw in items:
        item = raw.strip()
        if not item:
            continue
        norm = item.lower()
        if norm in seen:
            continue
        seen.add(norm)
        result.append(item)
        if limit is not None and len(result) >= limit:
            break
    return result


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
    """Deterministic implementation of personalized technical coaching synthesis.

    Preserves frozen V1 deterministic scores and claim verdicts exactly while
    synthesizing structured Phase 8E coaching feedback grounded in repository
    evidence, question-scoped rubrics, and blueprint coverage state.
    """

    def synthesize_from_state(
        self, state: Mapping[str, Any] | dict[str, Any]
    ) -> ComprehensiveReport:
        """Synthesize report using full InterviewState including Phase 7C/7D metadata."""
        return self.synthesize_report(
            interview_id=str(state.get("interview_id", "unknown_interview")),
            repo_id=str(state.get("repo_id", "unknown_repo")),
            turns=state.get("turns", []),
            candidate_id=state.get("candidate_id"),
            created_at=state.get("created_at"),
            completed_at=state.get("updated_at"),
            interview_type=state.get("interview_type"),
            difficulty=state.get("difficulty"),
            blueprint=state.get("blueprint"),
            memory=state.get("memory"),
            repository_version=state.get("indexed_version"),
        )

    def synthesize_report(
        self,
        interview_id: str,
        repo_id: str,
        turns: list[dict[str, Any]],
        candidate_id: str | None = None,
        created_at: str | None = None,
        completed_at: str | None = None,
        interview_type: str | None = None,
        difficulty: str | None = None,
        blueprint: dict[str, Any] | None = None,
        memory: dict[str, Any] | None = None,
        repository_version: dict[str, Any] | None = None,
    ) -> ComprehensiveReport:
        """Synthesize a complete ComprehensiveReport from evaluated interview turns."""
        now_ts = now_iso()
        c_at = created_at or (turns[0].get("created_at") if turns else now_ts) or now_ts
        comp_at = completed_at or (turns[-1].get("answered_at") if turns else now_ts) or now_ts
        clean_type = str(interview_type or "general").strip() or "general"
        clean_diff = str(difficulty or "medium").strip() or "medium"
        clean_repo_ver = dict(repository_version or {})

        if not turns:
            return self._build_empty_report(
                interview_id=interview_id,
                repo_id=repo_id,
                candidate_id=candidate_id,
                created_at=c_at,
                completed_at=comp_at,
                interview_type=clean_type,
                difficulty=clean_diff,
                blueprint=blueprint,
                repository_version=clean_repo_ver,
            )

        concepts_by_id, concepts_by_name = self._index_blueprint_concepts(blueprint)
        resolved_concepts, resolved_turns_map = self._detect_resolved_followups(turns, memory)

        # 1. Per-turn official score extraction & question-scoped coaching scorecards
        turn_scores: list[float] = []
        turn_scorecards: list[TurnScorecard] = []
        topic_turns: dict[str, list[dict[str, Any]]] = {}
        turn_scopes: list[tuple[list[str], list[str]]] = []

        primary_count = 0
        follow_up_count = 0
        fu_seq = 0

        for idx, turn in enumerate(turns):
            turn_idx = idx
            topic = _clean_prose(str(turn.get("topic") or "General")) or "General"
            raw_q = str(turn.get("question") or "").strip()
            question = _clean_prose(raw_q) or f"Question for turn #{turn_idx + 1}"
            raw_answer = str(turn.get("candidate_answer") or "").strip()
            is_follow_up = bool(turn.get("is_follow_up", False))

            if is_follow_up:
                follow_up_count += 1
                fu_seq += 1
                current_primary = max(1, primary_count)
                q_id = f"P{current_primary}-F{fu_seq}"
                fu_pos = fu_seq
            else:
                primary_count += 1
                fu_seq = 0
                current_primary = primary_count
                q_id = f"P{current_primary}"
                fu_pos = 0

            eval_data = turn.get("evaluation") or {}
            score = self._extract_turn_score(eval_data)
            turn_scores.append(score)

            correctness = bool(eval_data.get("correctness", score >= 5.0))
            applicable_dims = self._resolve_turn_applicable_dimensions(turn, question)
            filtered_weaknesses = self._filter_question_relevant_weaknesses(
                [str(w) for w in eval_data.get("weaknesses", []) if w],
                applicable_dims=applicable_dims,
                question=question,
                raw_answer=raw_answer,
            )
            turn_scopes.append((applicable_dims, filtered_weaknesses))

            strengths = _dedup_preserve_order(
                [_clean_prose(str(s)) for s in eval_data.get("strengths", []) if s]
            )

            full_answer = (
                _clean_prose(raw_answer) if raw_answer else "(No candidate answer recorded)"
            )
            if raw_answer:
                excerpt = full_answer[:300] + ("..." if len(full_answer) > 300 else "")
            else:
                excerpt = "(No candidate answer recorded)"

            matched_concept = self._match_blueprint_concept(
                turn=turn,
                topic=topic,
                concepts_by_id=concepts_by_id,
                concepts_by_name=concepts_by_name,
            )

            turn_coaching = self._build_turn_coaching_details(
                turn=turn,
                turn_number=turn_idx + 1,
                question_id=q_id,
                topic=topic,
                question=question,
                raw_answer=raw_answer,
                score=score,
                applicable_dims=applicable_dims,
                strengths=strengths,
                filtered_weaknesses=filtered_weaknesses,
                matched_concept=matched_concept,
                blueprint=blueprint,
            )

            scorecard = TurnScorecard(
                turn_index=turn_idx,
                topic=topic,
                question=question,
                candidate_answer_excerpt=excerpt,
                overall_score=score,
                correctness=correctness,
                is_follow_up=is_follow_up,
                key_strengths=strengths,
                key_gaps=filtered_weaknesses,
                question_id=q_id,
                primary_turn_number=current_primary,
                follow_up_position=fu_pos,
                full_candidate_answer=full_answer,
                applicable_dimensions=applicable_dims,
                explained_correctly=turn_coaching["explained_correctly"],
                missing_reasoning=turn_coaching["missing_reasoning"],
                incorrect_statements=turn_coaching["incorrect_statements"],
                unsupported_claims=turn_coaching["unsupported_claims"],
                relevant_evidence=turn_coaching["relevant_evidence"],
                recommended_improvement=turn_coaching["recommended_improvement"],
                suggested_answer_outline=turn_coaching["outline"],
                related_concepts_to_revise=turn_coaching["related_concepts"],
            )
            turn_scorecards.append(scorecard)

            topic_turns.setdefault(topic, []).append(turn)

        # 2. Overall Scoring (frozen official arithmetic mean, 0-10)
        overall_score = round(sum(turn_scores) / len(turn_scores), 2)
        overall_score = max(0.0, min(10.0, overall_score))
        performance_band = PerformanceBand.from_score(overall_score)

        # 3. Canonical 4-Dimension Breakdown (respecting applicable flags)
        dimensional_breakdown = self._aggregate_dimensions(turns)

        # 4. Topic Performance Aggregation (preserving filtered weaknesses when applicable)
        topic_breakdowns, weak_topics, strong_topics = self._aggregate_topics(
            topic_turns,
            turns=turns,
            turn_scopes=turn_scopes,
        )

        # 5. Evidence Highlights (from verified citations without fabrication)
        evidence_highlights = self._extract_evidence_highlights(turns)

        # 6. Discrepancy Explanations & Claim-Level Epistemic Review
        discrepancy_explanations = self._extract_discrepancy_explanations(
            turns,
            resolved_concepts=resolved_concepts,
            resolved_turns_map=resolved_turns_map,
        )
        claim_reviews = self._extract_claim_reviews(
            turns,
            resolved_concepts=resolved_concepts,
            resolved_turns_map=resolved_turns_map,
        )

        # 7. Coverage Analysis & Concept-Level Strengths / Gaps
        concept_strengths, concept_gaps, coverage_analysis = self._build_coverage_and_concepts(
            turns=turns,
            turn_scorecards=turn_scorecards,
            blueprint=blueprint,
            memory=memory,
            primary_count=primary_count,
            follow_up_count=follow_up_count,
            resolved_concepts=resolved_concepts,
            resolved_turns_map=resolved_turns_map,
        )

        # 8. Targeted Retry Practice Questions (unresolved discrepancies, gaps, or extensions)
        retry_questions = self._generate_retry_questions(
            repo_id=repo_id,
            weak_topics=weak_topics,
            discrepancies=discrepancy_explanations,
            turn_scorecards=turn_scorecards,
            difficulty=clean_diff,
            blueprint=blueprint,
        )

        # 9. Strengths, Growth Areas, Revision Roadmap, and Executive Assessment
        key_strengths, critical_growth_areas = self._aggregate_strengths_and_gaps(
            turns=turns,
            turn_scorecards=turn_scorecards,
            topic_breakdowns=topic_breakdowns,
            discrepancies=discrepancy_explanations,
            total_evaluated=len(turns),
        )

        revision_roadmap = self._build_revision_roadmap(
            discrepancies=discrepancy_explanations,
            concept_gaps=concept_gaps,
            claim_reviews=claim_reviews,
            weak_topics=weak_topics,
            coverage_analysis=coverage_analysis,
            blueprint=blueprint,
            turn_scorecards=turn_scorecards,
            concept_strengths=concept_strengths,
        )

        executive_assessment = self._build_executive_assessment(
            repo_id=repo_id,
            interview_type=clean_type,
            difficulty=clean_diff,
            primary_count=primary_count,
            follow_up_count=follow_up_count,
            total_evaluated=len(turns),
            overall_score=overall_score,
            blueprint=blueprint,
            coverage_analysis=coverage_analysis,
            key_strengths=key_strengths,
            discrepancies=discrepancy_explanations,
            concept_gaps=concept_gaps,
            revision_roadmap=revision_roadmap,
        )

        executive_summary = self._build_executive_summary(
            repo_id=repo_id,
            total_turns=len(turns),
            overall_score=overall_score,
            band=performance_band,
            strong_topics=strong_topics,
            weak_topics=weak_topics,
            discrepancies_count=len(discrepancy_explanations),
            primary_count=primary_count,
            follow_up_count=follow_up_count,
            coverage_analysis=coverage_analysis,
            is_limited_scope=executive_assessment.is_limited_scope,
        )

        recommendations = self._build_actionable_recommendations(
            weak_topics=weak_topics,
            discrepancies=discrepancy_explanations,
            growth_areas=critical_growth_areas,
            revision_roadmap=revision_roadmap,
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
            report_version="8e.1",
            interview_type=clean_type,
            difficulty=clean_diff,
            primary_questions_count=primary_count,
            follow_up_questions_count=follow_up_count,
            repository_version=clean_repo_ver,
            executive_assessment=executive_assessment,
            concept_strengths=concept_strengths,
            concept_gaps=concept_gaps,
            claim_reviews=claim_reviews,
            coverage_analysis=coverage_analysis,
            revision_roadmap=revision_roadmap,
        )

    # -----------------------------------------------------------------------
    # Blueprint & Resolution Helpers
    # -----------------------------------------------------------------------

    def _index_blueprint_concepts(
        self, blueprint: dict[str, Any] | None
    ) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
        """Build lookup dictionaries for blueprint concepts by ID and lowercase name."""
        by_id: dict[str, dict[str, Any]] = {}
        by_name: dict[str, dict[str, Any]] = {}
        if not isinstance(blueprint, dict):
            return by_id, by_name

        for raw in blueprint.get("concepts") or []:
            if not isinstance(raw, dict):
                continue
            cid = str(raw.get("concept_id") or "").strip()
            cname = str(raw.get("name") or "").strip()
            if cid:
                by_id[cid] = raw
            if cname:
                by_name[cname.lower()] = raw
        return by_id, by_name

    def _match_blueprint_concept(
        self,
        turn: dict[str, Any],
        topic: str,
        concepts_by_id: dict[str, dict[str, Any]],
        concepts_by_name: dict[str, dict[str, Any]],
    ) -> dict[str, Any] | None:
        """Resolve matching blueprint concept using rubric metadata or topic name."""
        rubric = turn.get("rubric") or {}
        if isinstance(rubric, dict):
            cid = str(rubric.get("concept_id") or "").strip()
            if cid and cid in concepts_by_id:
                return concepts_by_id[cid]
        topic_l = topic.lower()
        if topic_l in concepts_by_name:
            return concepts_by_name[topic_l]
        for cname_l, concept in concepts_by_name.items():
            if topic_l in cname_l or cname_l in topic_l:
                return concept
        return None

    def _detect_resolved_followups(
        self,
        turns: list[dict[str, Any]],
        memory: dict[str, Any] | None,
    ) -> tuple[set[str], dict[int, int]]:
        """Identify contradictions or gaps resolved in later follow-up turns."""
        resolved_concepts: set[str] = set()
        resolved_turns_map: dict[int, int] = {}

        if isinstance(memory, dict):
            for opp in memory.get("follow_up_queue") or []:
                if isinstance(opp, dict) and opp.get("resolved"):
                    cid = str(opp.get("concept_id") or "").strip()
                    if cid:
                        resolved_concepts.add(cid)

        # Track chronologically whether an incorrect turn was clarified cleanly later on same topic
        for idx, turn in enumerate(turns):
            eval_data = turn.get("evaluation") or {}
            discrepancies = eval_data.get("discrepancies") or []
            if not discrepancies:
                continue
            src_topic = str(turn.get("topic") or "").strip().lower()
            src_rubric = turn.get("rubric") or {}
            src_cid = (
                str(src_rubric.get("concept_id") or "").strip()
                if isinstance(src_rubric, dict)
                else ""
            )

            for later_idx, later in enumerate(turns[idx + 1 :], start=idx + 1):
                later_ev = later.get("evaluation") or {}
                later_disc = later_ev.get("discrepancies") or []
                later_topic = str(later.get("topic") or "").strip().lower()
                later_rubric = later.get("rubric") or {}
                later_cid = (
                    str(later_rubric.get("concept_id") or "").strip()
                    if isinstance(later_rubric, dict)
                    else ""
                )
                same_subject = (src_cid and src_cid == later_cid) or (
                    src_topic and src_topic == later_topic
                )
                if not same_subject:
                    continue
                later_score = self._extract_turn_score(later_ev)
                later_verifs = later_ev.get("verifications") or []
                has_supported_verif = any(
                    isinstance(v, dict) and str(v.get("verdict") or "").lower() == "supported"
                    for v in later_verifs
                )
                later_ans_len = len(str(later.get("candidate_answer") or "").strip())
                substantive_clarification = has_supported_verif or later_ans_len >= 35
                if (
                    not later_disc
                    and bool(later_ev.get("correctness", False))
                    and later_score >= 7.0
                    and substantive_clarification
                ):
                    resolved_turns_map[idx] = later_idx + 1
                    if src_cid:
                        resolved_concepts.add(src_cid)
                    break

        return resolved_concepts, resolved_turns_map

    def _resolve_turn_applicable_dimensions(self, turn: dict[str, Any], question: str) -> list[str]:
        """Determine which evaluation dimensions were genuinely applicable to this turn."""
        eval_data = turn.get("evaluation") or {}
        rubric = eval_data.get("rubric") or turn.get("rubric")
        dims_dict = eval_data.get("dimensions")
        inferred_stage = (
            str(rubric.get("stage")) if isinstance(rubric, dict) and rubric.get("stage") else None
        )
        topic_lower = str(turn.get("topic") or "").strip().lower()
        if not inferred_stage and topic_lower in (
            "purpose",
            "project purpose",
            "project understanding",
        ):
            inferred_stage = InterviewStage.PROJECT_UNDERSTANDING.value

        inferred_angle = (
            str(rubric.get("investigation_angle"))
            if isinstance(rubric, dict) and rubric.get("investigation_angle")
            else None
        )

        if isinstance(dims_dict, dict):
            explicit_app = [
                key
                for key, _ in CANONICAL_DIMENSIONS
                if isinstance(dims_dict.get(key), dict)
                and dims_dict[key].get("applicable") is not False
            ]
            # Pre-8B historical runs marked all 4 dimensions applicable even on Stage 1 purpose;
            # refine coaching scope using infer_question_dimension_policy without altering scores.
            if (
                rubric is None
                or not isinstance(rubric, dict)
                or not rubric.get("applicable_dimensions")
            ):
                inferred, _ = infer_question_dimension_policy(
                    question,
                    rubric,
                    stage=inferred_stage,
                    investigation_angle=inferred_angle,
                )
                return inferred
            if explicit_app:
                return explicit_app

        inferred, _ = infer_question_dimension_policy(
            question,
            rubric if isinstance(rubric, dict) else None,
            stage=inferred_stage,
            investigation_angle=inferred_angle,
            follow_up_type="clarification" if turn.get("is_follow_up") else None,
        )
        return inferred

    def _filter_question_relevant_weaknesses(
        self,
        raw_weaknesses: list[str],
        applicable_dims: list[str],
        question: str,
        raw_answer: str = "",
    ) -> list[str]:
        """Remove generic boilerplate gaps outside question scope or already addressed in answer."""
        q_lower = question.lower()
        ans_lower = (raw_answer or "").lower()
        addressed_degradation = any(
            kw in ans_lower
            for kw in ("degrad", "unavailable", "unreachable", "health check", "fallback", "error")
        )
        addressed_timeouts = "timeout" in ans_lower
        addressed_invalid = "invalid" in ans_lower
        filtered: list[str] = []
        for raw_w in raw_weaknesses:
            w = _clean_prose(raw_w)
            w_lower = w.lower()
            if "implementation_depth" not in applicable_dims and any(
                p in w_lower for p in _IRRELEVANT_IMPL_PATTERNS
            ):
                continue
            if "edge_case_awareness" not in applicable_dims and any(
                p in w_lower for p in _IRRELEVANT_EDGE_PATTERNS
            ):
                continue
            if (
                "edge_case_awareness" in applicable_dims
                and addressed_degradation
                and any(p in w_lower for p in _IRRELEVANT_EDGE_PATTERNS)
            ):
                missing_parts: list[str] = []
                if not addressed_timeouts:
                    missing_parts.append("request timeouts")
                if not addressed_invalid:
                    missing_parts.append("invalid-input validation")
                if missing_parts:
                    filtered.append(
                        "Addressed service unavailability/degradation; could also specify "
                        + " and ".join(missing_parts)
                        + "."
                    )
                continue
            if (
                "trade-off" not in q_lower
                and "tradeoff" not in q_lower
                and "why " not in q_lower
                and any(p in w_lower for p in _IRRELEVANT_ARCH_PATTERNS)
            ):
                continue
            filtered.append(w)
        return _dedup_preserve_order(filtered)

    # -----------------------------------------------------------------------
    # Internal Aggregation & Coaching Helpers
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

    def _aggregate_dimensions(self, turns: list[dict[str, Any]]) -> list[DimensionSummary]:
        """Aggregate 4 canonical rubric dimensions across all evaluated turns."""
        dim_scores: dict[str, list[float]] = {key: [] for key, _ in CANONICAL_DIMENSIONS}
        dim_strengths: dict[str, list[str]] = {key: [] for key, _ in CANONICAL_DIMENSIONS}
        dim_gaps: dict[str, list[str]] = {key: [] for key, _ in CANONICAL_DIMENSIONS}

        for idx, turn in enumerate(turns):
            eval_data = turn.get("evaluation") or {}
            dims = eval_data.get("dimensions")
            q_text = _clean_prose(str(turn.get("question") or "")) or f"Question #{idx + 1}"
            raw_ans = str(turn.get("candidate_answer") or "")
            applicable_dims = self._resolve_turn_applicable_dimensions(turn, q_text)

            is_short_synthetic_stub = (
                turn.get("rubric") is None
                and eval_data.get("rubric") is None
                and len(q_text.strip()) < 12
            )

            if isinstance(dims, dict):
                for key, _ in CANONICAL_DIMENSIONS:
                    if not is_short_synthetic_stub and key not in applicable_dims:
                        continue
                    d_data = dims.get(key)
                    if isinstance(d_data, dict):
                        if d_data.get("applicable") is False:
                            continue
                        raw_score = d_data.get("score")
                        if isinstance(raw_score, (int, float)):
                            dim_scores[key].append(float(raw_score))
                        for s in d_data.get("strengths", []):
                            cs = _clean_prose(str(s))
                            if cs and cs not in dim_strengths[key]:
                                dim_strengths[key].append(cs)
                        raw_gaps = [str(g) for g in d_data.get("gaps", []) if g]
                        filtered_gaps = self._filter_question_relevant_weaknesses(
                            raw_gaps,
                            applicable_dims=applicable_dims,
                            question=q_text,
                            raw_answer=raw_ans,
                        )
                        for cg in filtered_gaps:
                            if cg and cg not in dim_gaps[key]:
                                dim_gaps[key].append(cg)
            else:
                turn_overall = self._extract_turn_score(eval_data)
                scaled_score = max(1.0, min(5.0, round(turn_overall / 2.0, 1)))

                legacy_acc = eval_data.get("technical_accuracy")
                legacy_ground = eval_data.get("codebase_grounding")
                legacy_depth = eval_data.get("reasoning_and_depth")

                if "technical_accuracy" in applicable_dims:
                    dim_scores["technical_accuracy"].append(
                        float(legacy_acc) / 2.0
                        if isinstance(legacy_acc, (int, float))
                        else scaled_score
                    )
                if "implementation_depth" in applicable_dims:
                    dim_scores["implementation_depth"].append(
                        float(legacy_ground) / 2.0
                        if isinstance(legacy_ground, (int, float))
                        else scaled_score
                    )
                if "architectural_clarity" in applicable_dims:
                    dim_scores["architectural_clarity"].append(
                        float(legacy_depth) / 2.0
                        if isinstance(legacy_depth, (int, float))
                        else scaled_score
                    )
                if "edge_case_awareness" in applicable_dims:
                    dim_scores["edge_case_awareness"].append(scaled_score)

        summaries: list[DimensionSummary] = []
        for key, display_name in CANONICAL_DIMENSIONS:
            scores = dim_scores[key]
            if not scores:
                summaries.append(
                    DimensionSummary(
                        dimension_name=key,
                        average_score=3.0,
                        ten_scale_score=0.0,
                        top_strengths=[],
                        common_gaps=[],
                        rationale_summary=(
                            f"{display_name}: not assessed (outside asked questions' scope)."
                        ),
                        applicable=False,
                        assessed_turns=0,
                    )
                )
                continue

            avg_1_5 = round(sum(scores) / len(scores), 2)
            avg_1_5 = max(1.0, min(5.0, avg_1_5))
            ten_scale = round(avg_1_5 * 2.0, 1)

            t_count = len(scores)
            turn_suffix = "s" if t_count != 1 else ""
            rationale = (
                f"{display_name}: evaluated at {avg_1_5:.1f}/5.0 "
                f"({ten_scale:.1f}/10.0 across {t_count} applicable turn{turn_suffix})."
            )

            summaries.append(
                DimensionSummary(
                    dimension_name=key,
                    average_score=avg_1_5,
                    ten_scale_score=ten_scale,
                    top_strengths=dim_strengths[key][:4],
                    common_gaps=dim_gaps[key][:4],
                    rationale_summary=rationale,
                    applicable=True,
                    assessed_turns=t_count,
                )
            )

        return summaries

    def _aggregate_topics(
        self,
        topic_turns: dict[str, list[dict[str, Any]]],
        turns: list[dict[str, Any]] | None = None,
        turn_scopes: list[tuple[list[str], list[str]]] | None = None,
    ) -> tuple[list[TopicPerformance], list[str], list[str]]:
        """Aggregate performance by architectural topic, applying 7.0 passing threshold."""
        topic_breakdowns: list[TopicPerformance] = []
        weak_topics: list[str] = []
        strong_topics: list[str] = []

        scope_by_turn_id: dict[int, list[str]] = {}
        if turns and turn_scopes and len(turns) == len(turn_scopes):
            for t, (_, filtered_w) in zip(turns, turn_scopes, strict=True):
                scope_by_turn_id[id(t)] = filtered_w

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

                q_text = _clean_prose(str(turn.get("question") or ""))
                if q_text and q_text not in questions:
                    questions.append(q_text)

                for st in eval_data.get("strengths", []):
                    cst = _clean_prose(str(st))
                    if cst and cst not in strengths:
                        strengths.append(cst)

                w_source = scope_by_turn_id.get(id(turn))
                if w_source is None:
                    w_source = [
                        _clean_prose(str(wk)) for wk in eval_data.get("weaknesses", []) if wk
                    ]
                for wk in w_source:
                    if wk and wk not in weaknesses:
                        weaknesses.append(wk)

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

    def _build_turn_coaching_details(
        self,
        turn: dict[str, Any],
        turn_number: int,
        question_id: str,
        topic: str,
        question: str,
        raw_answer: str,
        score: float,
        applicable_dims: list[str],
        strengths: list[str],
        filtered_weaknesses: list[str],
        matched_concept: dict[str, Any] | None,
        blueprint: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Build structured question-scoped coaching and evidence-grounded outline for one turn."""
        eval_data = turn.get("evaluation") or {}
        claims = eval_data.get("claims") or []
        verifications = eval_data.get("verifications") or []
        discrepancies = eval_data.get("discrepancies") or []

        claims_by_id: dict[str, dict[str, Any]] = {}
        for cl in claims:
            if isinstance(cl, dict) and cl.get("claim_id"):
                claims_by_id[str(cl["claim_id"])] = cl

        explained_correctly: list[str] = list(strengths)
        unsupported_claims: list[str] = []
        incorrect_statements: list[str] = []
        substantive_refs: list[str] = []
        import_only_refs: list[str] = []
        verified_snippets: list[tuple[str, str, str | None]] = []

        turn_chunks = [c for c in (turn.get("context_chunks") or []) if isinstance(c, dict)]
        for v in verifications:
            if not isinstance(v, dict):
                continue
            cid = str(v.get("claim_id") or "")
            cl_obj = claims_by_id.get(cid, {})
            stmt = _clean_prose(str(cl_obj.get("statement") or cl_obj.get("quote") or ""))
            if stmt and is_conversational_filler(stmt):
                continue
            category = str(cl_obj.get("category") or "implementation").lower()
            verdict = str(v.get("verdict") or "unverified_insufficient_evidence").lower()
            basis = str(v.get("evidence_basis") or "").lower()
            raw_v_cits = v.get("citations") or []

            for cit in raw_v_cits:
                cit_d = (
                    cit
                    if isinstance(cit, dict)
                    else (cit.model_dump() if hasattr(cit, "model_dump") else {})
                )
                ref_str = _format_citation_ref(cit_d)
                f_path = str(cit_d.get("file_path") or "").strip()
                snippet = str(cit_d.get("snippet") or "").strip()
                sym = str(cit_d.get("symbol_name") or "").strip() or None
                imp_only = bool(
                    f_path
                    and snippet
                    and is_import_only_chunk(snippet, symbol_name=sym, file_path=f_path)
                )
                if ref_str:
                    if imp_only:
                        if ref_str not in import_only_refs:
                            import_only_refs.append(ref_str)
                    elif ref_str not in substantive_refs:
                        substantive_refs.append(ref_str)
                if f_path and f_path != "unknown" and not imp_only:
                    verified_snippets.append((f_path, snippet, sym))

            all_imp_only = _citations_are_all_import_only(raw_v_cits, turn_chunks)
            cit_chunk_refs = _citations_to_chunk_refs(raw_v_cits)

            if verdict == ClaimVerdict.SUPPORTED.value and stmt:
                sub_parts = split_performance_metric_clauses(stmt)
                for sub_stmt in sub_parts:
                    if has_unverified_performance_metric(sub_stmt) and not (
                        is_metric_literally_in_chunks(sub_stmt, cit_chunk_refs)
                    ):
                        unsupported_claims.append(sub_stmt)
                        continue
                    if all_imp_only and _BEHAVIORAL_CLAIM_RE.search(sub_stmt):
                        unsupported_claims.append(sub_stmt)
                        continue
                    if not any(sub_stmt[:40].lower() in s.lower() for s in explained_correctly):
                        explained_correctly.append(sub_stmt)
            elif verdict == ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE.value:
                if category not in ("uncertainty", "motivation") and basis != "candidate_reported":
                    if stmt:
                        unsupported_claims.append(stmt)

        for d in discrepancies:
            if not isinstance(d, dict):
                continue
            claimed = _clean_prose(str(d.get("claimed_assertion") or ""))
            reality = _clean_prose(str(d.get("actual_codebase_behavior") or ""))
            if claimed:
                line = f"{claimed} (codebase shows: {reality})" if reality else claimed
                incorrect_statements.append(line)
            for cit in d.get("evidence_citations") or []:
                cit_d = (
                    cit
                    if isinstance(cit, dict)
                    else (cit.model_dump() if hasattr(cit, "model_dump") else {})
                )
                ref_str = _format_citation_ref(cit_d)
                if ref_str and ref_str not in substantive_refs:
                    substantive_refs.append(ref_str)

        # Supplement evidence refs from verified turn context_chunks, prioritizing mentioned/target
        # files and skipping import-only headers when substantive code exists.
        mentioned_files = {
            p.lower() for p in extract_mentioned_file_paths(f"{question}\n{raw_answer}")
        }
        target_files = (
            {
                str(m).replace("\\", "/").lstrip("./").lower()
                for m in (matched_concept.get("relevant_modules") or [])
                if m
            }
            if matched_concept
            else set()
        )
        prioritized_chunks = sorted(
            [c for c in (turn.get("context_chunks") or []) if isinstance(c, dict)],
            key=lambda c: (
                str(c.get("file_path") or "").replace("\\", "/").lstrip("./").lower()
                in (mentioned_files | target_files),
                not is_import_only_chunk(
                    str(c.get("content") or ""),
                    symbol_name=c.get("symbol_name"),
                    file_path=str(c.get("file_path") or ""),
                ),
            ),
            reverse=True,
        )
        for chunk in prioritized_chunks:
            if len(substantive_refs) >= 4:
                break
            f_path = str(chunk.get("file_path") or "").strip()
            if not f_path or f_path == "unknown":
                continue
            content = str(chunk.get("content") or "").strip()
            sym = chunk.get("symbol_name")
            imp_only = is_import_only_chunk(content, symbol_name=sym, file_path=f_path)
            cit_d = {
                "file_path": f_path,
                "start_line": chunk.get("start_line"),
                "end_line": chunk.get("end_line"),
                "symbol_name": sym,
            }
            ref_str = _format_citation_ref(cit_d)
            if not ref_str:
                continue
            if imp_only:
                if ref_str not in import_only_refs:
                    import_only_refs.append(ref_str)
                continue
            if ref_str not in substantive_refs:
                substantive_refs.append(ref_str)
            if content:
                verified_snippets.append((f_path, content, str(sym) if sym else None))

        evidence_refs = _dedup_preserve_order(
            substantive_refs if substantive_refs else import_only_refs,
            limit=4,
        )
        explained_correctly = _dedup_preserve_order(explained_correctly, limit=4)
        unsupported_claims = _dedup_preserve_order(unsupported_claims, limit=3)
        incorrect_statements = _dedup_preserve_order(incorrect_statements, limit=3)
        missing_reasoning = _dedup_preserve_order(filtered_weaknesses, limit=4)

        outline = self._build_turn_answer_outline(
            turn_number=turn_number,
            question_id=question_id,
            topic=topic,
            question=question,
            raw_answer=raw_answer,
            applicable_dims=applicable_dims,
            evidence_refs=evidence_refs,
            has_substantive_evidence=bool(substantive_refs),
            discrepancies=discrepancies,
            matched_concept=matched_concept,
            blueprint=blueprint,
            explained_correctly=explained_correctly,
            verified_snippets=verified_snippets,
        )

        # Question-scoped improvement recommendation
        if incorrect_statements:
            rec_imp = (
                f"Reconcile the inaccurate statement against verified evidence "
                f"({evidence_refs[0] if evidence_refs else 'the repository source files'}) "
                "and distinguish implemented behavior from assumptions."
            )
        elif unsupported_claims:
            rec_imp = (
                "Anchor technical claims directly in verified repository files or measurements; "
                "explicitly separate observed code behavior from unverified assumptions."
            )
        elif missing_reasoning:
            rec_imp = f"Strengthen this response by addressing: {missing_reasoning[0]}"
        elif not raw_answer or len(raw_answer) < 20:
            rec_imp = (
                f"Provide a structured walkthrough of {topic} citing concrete responsibilities "
                "or repository evidence."
            )
        elif score >= 8.0:
            rec_imp = (
                "Solid response for this question scope; to sharpen further in live interviews, "
                "tie explanations directly to module boundaries or failure conditions when asked."
            )
        else:
            rec_imp = (
                f"Connect high-level statements about {topic} to concrete repository mechanisms "
                "verified in the referenced modules."
            )

        related: list[str] = [topic]
        if matched_concept:
            for mod in matched_concept.get("relevant_modules") or []:
                if isinstance(mod, str) and mod.strip():
                    related.append(f"`{mod.strip()}`")
        related = _dedup_preserve_order(related, limit=4)

        return {
            "explained_correctly": explained_correctly,
            "missing_reasoning": missing_reasoning,
            "incorrect_statements": incorrect_statements,
            "unsupported_claims": unsupported_claims,
            "relevant_evidence": evidence_refs,
            "recommended_improvement": rec_imp,
            "outline": outline,
            "related_concepts": related,
        }

    def _build_turn_answer_outline(
        self,
        turn_number: int,
        question_id: str,
        topic: str,
        question: str,
        raw_answer: str,
        applicable_dims: list[str],
        evidence_refs: list[str],
        has_substantive_evidence: bool,
        discrepancies: list[dict[str, Any]],
        matched_concept: dict[str, Any] | None,
        blueprint: dict[str, Any] | None,
        explained_correctly: list[str],
        verified_snippets: list[tuple[str, str, str | None]],
    ) -> SuggestedAnswerOutline:
        """Synthesize a question-scoped, strictly evidence-grounded answer improvement outline."""
        q_lower = question.lower()
        bp_purpose = (
            _clean_prose(str(blueprint.get("project_purpose") or ""))
            if isinstance(blueprint, dict)
            else ""
        )
        bp_problem = (
            _clean_prose(str(blueprint.get("problem_statement") or ""))
            if isinstance(blueprint, dict)
            else ""
        )
        expected_list = (
            [_clean_prose(str(e)) for e in matched_concept.get("expected_understanding") or [] if e]
            if matched_concept
            else []
        )
        concept_desc = (
            _clean_prose(str(matched_concept.get("description") or "")) if matched_concept else ""
        )
        concept_mods = (
            [
                f"`{m.strip()}`"
                for m in matched_concept.get("relevant_modules") or []
                if isinstance(m, str) and m.strip()
            ]
            if matched_concept
            else []
        )
        supporting_evidence = _dedup_preserve_order(evidence_refs or concept_mods, limit=4)

        # Core thesis anchored in actual repository facts or clear outline goal
        if discrepancies and isinstance(discrepancies[0], dict):
            reality = _clean_prose(str(discrepancies[0].get("actual_codebase_behavior") or ""))
            core_point = (
                f"In `{topic}`, the actual implementation reflects: {reality}."
                if reality
                else f"Anchor the explanation of `{topic}` in verified repository code."
            )
        elif (
            "purpose" in topic.lower()
            or "problem" in q_lower
            or "solve" in q_lower
            or "challenge" in q_lower
            or "motivation" in q_lower
        ) and (bp_purpose or bp_problem):
            core_point = bp_purpose or bp_problem
        elif expected_list:
            core_point = expected_list[0]
        elif concept_desc:
            core_point = concept_desc
        elif explained_correctly:
            core_point = explained_correctly[0]
        else:
            core_point = (
                f"Focus directly on the core responsibility and observable behavior of {topic}."
            )

        # Technical explanation derived solely from available verified context
        explanation_parts: list[str] = []
        if bp_problem and (
            "purpose" in topic.lower()
            or "problem" in q_lower
            or "challenge" in q_lower
            or "motivation" in q_lower
        ):
            explanation_parts.append(f"Problem context: {bp_problem}")
        if len(expected_list) > 1:
            explanation_parts.append("; ".join(expected_list[1:3]))
        elif expected_list and expected_list[0] != core_point:
            explanation_parts.append(expected_list[0])
        elif concept_desc and concept_desc != core_point:
            explanation_parts.append(concept_desc)
        elif supporting_evidence:
            explanation_parts.append(
                f"Trace how {topic} operates directly through {', '.join(supporting_evidence[:2])}."
            )

        technical_explanation = (
            " ".join(explanation_parts).strip()
            or f"Explain the specific mechanism requested for {topic} using concrete files."
        )

        # Applicable trade-off & limitation ONLY when relevant to the question asked
        tradeoff: str | None = None
        if (
            "architectural_clarity" in applicable_dims
            or "trade-off" in q_lower
            or "tradeoff" in q_lower
            or "why " in q_lower
            or "alternative" in q_lower
        ):
            if matched_concept and matched_concept.get("potential_follow_ups"):
                fu_hint = _clean_prose(str(matched_concept["potential_follow_ups"][0]))
                tradeoff = f"Consider the design trade-off or constraint highlighted by: {fu_hint}"
            elif "decision" in topic.lower() or "why " in q_lower or "trade" in q_lower:
                tradeoff = (
                    f"State what was gained by choosing the {topic} approach "
                    "and what constraint or complexity it introduces."
                )

        limitation: str | None = None
        if (
            "edge_case_awareness" in applicable_dims
            or "limit" in q_lower
            or "fail" in q_lower
            or "edge" in q_lower
            or "error" in q_lower
        ):
            bp_unknowns = (
                [
                    _clean_prose(str(u))
                    for u in blueprint.get("known_limitations_and_unknowns") or []
                    if u
                ]
                if isinstance(blueprint, dict)
                else []
            )
            if discrepancies:
                limitation = (
                    "Avoid generalizing beyond verified repository guarantees or "
                    "assuming unconfigured behavior."
                )
            elif bp_unknowns:
                limitation = bp_unknowns[0]
            else:
                limitation = (
                    f"Note boundary conditions or failure modes directly observable in {topic}."
                )

        # Strict quality gate: compose an illustrative example answer ONLY from verified
        # repository-sourced facts (never generic evaluator strengths, raw candidate answer text,
        # imperative planning instructions, or unverified performance metrics).
        is_purpose_q = (
            "purpose" in topic.lower()
            or "problem" in q_lower
            or "solve" in q_lower
            or "challenge" in q_lower
            or "motivation" in q_lower
        )
        factual_statements: list[str] = []
        if discrepancies and isinstance(discrepancies[0], dict):
            reality = _clean_prose(str(discrepancies[0].get("actual_codebase_behavior") or ""))
            if reality and not _looks_like_instruction_prompt(reality):
                factual_statements.append(
                    f"In `{topic}`, the verified codebase behavior {reality.lstrip('In ').strip()}"
                    if not reality.lower().startswith(("in ", "the ", "this ", "it "))
                    else reality
                )
        if is_purpose_q:
            for candidate_fact in (bp_purpose, bp_problem):
                if (
                    candidate_fact
                    and not _looks_like_instruction_prompt(candidate_fact)
                    and not _looks_like_evaluator_commentary(candidate_fact)
                ):
                    factual_statements.append(candidate_fact)
        if (
            concept_desc
            and not _looks_like_instruction_prompt(concept_desc)
            and not _looks_like_evaluator_commentary(concept_desc)
        ):
            factual_statements.append(concept_desc)

        factual_statements = _dedup_preserve_order(factual_statements, limit=2)
        has_rich_grounding = _passes_illustrative_answer_gate(
            factual_statements,
            raw_answer=raw_answer,
            is_purpose_question=is_purpose_q,
            has_substantive_evidence=has_substantive_evidence,
            has_blueprint_purpose=bool(bp_purpose or bp_problem),
            has_discrepancy=bool(discrepancies),
        )

        illustrative_example: str | None = None
        outline_note: str | None = None

        if has_rich_grounding:
            lead = factual_statements[0].rstrip(".")
            second = f" {factual_statements[1].rstrip('.')}." if len(factual_statements) > 1 else ""
            ev_clause = ""
            if evidence_refs:
                ev_clause = f" This is grounded in {', '.join(evidence_refs[:2])}."
            elif verified_snippets:
                sym_parts = [
                    f"`{sym}` in `{fp}`" if sym else f"`{fp}`"
                    for fp, _, sym in verified_snippets[:2]
                ]
                ev_clause = f" This is grounded in {', '.join(sym_parts)}."
            illustrative_example = (
                f"Illustrative example (Turn #{turn_number}, {question_id}): "
                f"{lead}.{second}{ev_clause}"
            ).strip()
            if not has_substantive_evidence:
                outline_note = (
                    "Grounded in repository knowledge profile/documentation; inspect exact "
                    "implementation symbols in the referenced modules for deeper code detail."
                )
        else:
            if evidence_refs and not has_substantive_evidence:
                missing_reason = "only import-level stubs were retrieved"
            elif (
                factual_statements
                and _token_overlap_ratio(" ".join(factual_statements), raw_answer) > 0.65
            ):
                missing_reason = (
                    "deterministic synthesis cannot provide a distinct example beyond "
                    "the candidate's phrasing"
                )
            else:
                missing_reason = "insufficient substantive repository code evidence was retrieved"
            outline_note = (
                f"Insufficient repository code evidence for `{topic}` ({missing_reason}); "
                "use the structured outline above and inspect the target modules directly."
            )

        return SuggestedAnswerOutline(
            core_point=core_point,
            supporting_repository_evidence=supporting_evidence,
            technical_explanation=technical_explanation,
            relevant_engineering_tradeoff=tradeoff,
            important_limitation=limitation,
            illustrative_example_answer=illustrative_example,
            evidence_sufficient_for_example=has_rich_grounding,
            outline_note=outline_note,
        )

    def _extract_evidence_highlights(self, turns: list[dict[str, Any]]) -> list[EvidenceHighlight]:
        """Extract verified code citations and quotes from turn evaluations without fabrication."""
        highlights: list[EvidenceHighlight] = []
        seen_keys: set[str] = set()

        for turn in turns:
            eval_data = turn.get("evaluation") or {}
            verifications = eval_data.get("verifications") or []

            claims_map: dict[str, str] = {}
            for cl in eval_data.get("claims") or []:
                if isinstance(cl, dict):
                    c_id = cl.get("claim_id")
                    stmt = cl.get("statement") or cl.get("quote")
                    if c_id and stmt:
                        cleaned_s = _clean_prose(str(stmt))
                        if cleaned_s and not is_conversational_filler(cleaned_s):
                            claims_map[str(c_id)] = cleaned_s
                elif hasattr(cl, "claim_id") and hasattr(cl, "statement"):
                    stmt = getattr(cl, "statement", None) or getattr(cl, "quote", None)
                    if cl.claim_id and stmt:
                        cleaned_s = _clean_prose(str(stmt))
                        if cleaned_s and not is_conversational_filler(cleaned_s):
                            claims_map[str(cl.claim_id)] = cleaned_s

            turn_substantive: list[EvidenceHighlight] = []
            turn_import_only: list[EvidenceHighlight] = []

            for v in verifications:
                if not isinstance(v, dict):
                    continue
                verdict_str = v.get("verdict", "unverified_insufficient_evidence")
                try:
                    verdict = ClaimVerdict(verdict_str)
                except ValueError:
                    verdict = ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE

                if verdict == ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE:
                    continue

                citations = v.get("citations") or []
                reasoning = _clean_prose(str(v.get("reasoning") or ""))
                v_claim_id = str(v.get("claim_id") or "")
                matched_quote = claims_map.get(v_claim_id)
                cit_chunk_refs = _citations_to_chunk_refs(citations)

                # Exclude unverified quantitative/SLA portions from [SUPPORTED] evidence highlights
                if matched_quote and verdict == ClaimVerdict.SUPPORTED:
                    sub_parts = split_performance_metric_clauses(matched_quote)
                    supported_parts = [
                        p
                        for p in sub_parts
                        if not (
                            has_unverified_performance_metric(p)
                            and not is_metric_literally_in_chunks(p, cit_chunk_refs)
                        )
                    ]
                    if not supported_parts:
                        continue
                    matched_quote = "; ".join(supported_parts)

                for cit in citations:
                    c_dict = (
                        cit
                        if isinstance(cit, dict)
                        else (cit.model_dump() if hasattr(cit, "model_dump") else {})
                    )
                    f_path = str(c_dict.get("file_path") or "").strip()
                    if not f_path or f_path == "unknown":
                        continue

                    s_line = c_dict.get("start_line")
                    e_line = c_dict.get("end_line")
                    sym = c_dict.get("symbol_name")
                    snippet = c_dict.get("snippet")
                    cit_rationale = _clean_prose(str(c_dict.get("rationale") or ""))
                    imp_only = bool(
                        snippet
                        and is_import_only_chunk(str(snippet), symbol_name=sym, file_path=f_path)
                    )

                    # Do not surface import-only stubs as [SUPPORTED] proof of behavioral claims
                    if imp_only and verdict == ClaimVerdict.SUPPORTED:
                        if matched_quote and _BEHAVIORAL_CLAIM_RE.search(matched_quote):
                            continue

                    hl_verdict: ClaimVerdict = verdict
                    if imp_only:
                        item_explanation = (
                            f"Import-only header snippet in `{f_path}` "
                            "(does not independently establish runtime behavior)."
                        )
                        hl_verdict = (
                            ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE
                            if verdict == ClaimVerdict.SUPPORTED
                            else verdict
                        )
                    elif cit_rationale:
                        item_explanation = cit_rationale
                    elif reasoning and (len(citations) <= 1 or f_path in reasoning):
                        item_explanation = reasoning
                    else:
                        sym_note = f" (symbol `{sym}`)" if sym else ""
                        line_note = f" (lines {s_line}-{e_line})" if s_line and e_line else ""
                        item_explanation = (
                            f"Matched repository evidence in `{f_path}`{sym_note}{line_note}."
                        )

                    dedup_key = f"{f_path}:{s_line}:{e_line}:{sym or ''}"
                    if dedup_key in seen_keys:
                        continue
                    seen_keys.add(dedup_key)

                    fallback_claim = item_explanation[:120]
                    claim_str = matched_quote or fallback_claim
                    hl = EvidenceHighlight(
                        claim_quote=claim_str,
                        verdict=hl_verdict,
                        file_path=f_path,
                        start_line=s_line,
                        end_line=e_line,
                        symbol_name=sym,
                        snippet=snippet,
                        explanation=item_explanation,
                    )
                    if imp_only:
                        turn_import_only.append(hl)
                    else:
                        turn_substantive.append(hl)

            highlights.extend(turn_substantive if turn_substantive else turn_import_only)

        return highlights

    def _extract_discrepancy_explanations(
        self,
        turns: list[dict[str, Any]],
        resolved_concepts: set[str] | None = None,
        resolved_turns_map: dict[int, int] | None = None,
    ) -> list[DiscrepancyExplanation]:
        """Extract factual codebase contradictions with resolved vs unresolved status."""
        explanations: list[DiscrepancyExplanation] = []
        seen_ids: set[str] = set()
        r_concepts = resolved_concepts or set()
        r_turns = resolved_turns_map or {}

        for idx, turn in enumerate(turns):
            topic = _clean_prose(str(turn.get("topic") or "General")) or "General"
            eval_data = turn.get("evaluation") or {}
            discrepancies = eval_data.get("discrepancies") or []
            rubric = turn.get("rubric") or {}
            cid = str(rubric.get("concept_id") or "") if isinstance(rubric, dict) else ""

            for disc in discrepancies:
                d_dict = (
                    disc
                    if isinstance(disc, dict)
                    else (disc.model_dump() if hasattr(disc, "model_dump") else {})
                )
                disc_id = str(d_dict.get("discrepancy_id") or "")
                if disc_id and disc_id in seen_ids:
                    continue
                if disc_id:
                    seen_ids.add(disc_id)

                claimed = _clean_prose(str(d_dict.get("claimed_assertion") or ""))
                actual = _clean_prose(str(d_dict.get("actual_codebase_behavior") or ""))
                explanation = _clean_prose(str(d_dict.get("explanation") or ""))
                raw_sev = str(d_dict.get("severity") or "moderate").lower()
                try:
                    sev = DiscrepancySeverity(raw_sev)
                except ValueError:
                    sev = DiscrepancySeverity.MODERATE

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

                resolved_by_turn = r_turns.get(idx)
                is_res = bool(resolved_by_turn is not None or (cid and cid in r_concepts))
                res_note: str | None = None
                if resolved_by_turn is not None:
                    res_note = f"Clarified accurately in follow-up Turn #{resolved_by_turn}."
                elif cid and cid in r_concepts:
                    res_note = "Clarified during subsequent adaptive follow-up."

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
                        turn_number=idx + 1,
                        is_resolved=is_res,
                        resolution_note=res_note,
                    )
                )

        return explanations

    def _resolve_evidence_basis(
        self,
        raw_basis: str | None,
        verdict: str,
        category: str,
        citations: list[Any],
        is_retracted: bool,
    ) -> str:
        """Normalize epistemic EvidenceBasis preserving all 7 distinctions cleanly."""
        if raw_basis:
            try:
                return EvidenceBasis(raw_basis.lower()).value
            except ValueError:
                pass

        if verdict == ClaimVerdict.CONTRADICTED.value:
            return EvidenceBasis.CONTRADICTED.value
        if verdict == ClaimVerdict.SUPPORTED.value:
            for c in citations:
                fp = (
                    str(c.get("file_path") or "")
                    if isinstance(c, dict)
                    else str(getattr(c, "file_path", "") or "")
                ).lower()
                if any(fp.endswith(s) or s in fp for s in _DOC_PATH_SUFFIXES):
                    return EvidenceBasis.DOCUMENTED.value
            return EvidenceBasis.VERIFIED_IMPLEMENTATION.value
        if verdict == ClaimVerdict.GENERAL_KNOWLEDGE.value:
            return EvidenceBasis.REASONABLE_INFERENCE.value
        if category == "motivation":
            return EvidenceBasis.CANDIDATE_REPORTED.value
        if is_retracted:
            return EvidenceBasis.CANDIDATE_REPORTED.value
        if category in ("benchmark", "implementation", "dependency", "architecture"):
            return EvidenceBasis.UNSUPPORTED.value
        return EvidenceBasis.INSUFFICIENT_EVIDENCE.value

    def _extract_claim_reviews(
        self,
        turns: list[dict[str, Any]],
        resolved_concepts: set[str],
        resolved_turns_map: dict[int, int],
    ) -> list[ClaimReviewItem]:
        """Extract all technical claims across turns preserving 7 epistemic EvidenceBasis states."""
        items: list[ClaimReviewItem] = []

        for idx, turn in enumerate(turns):
            seq_turn_num = idx + 1
            topic = _clean_prose(str(turn.get("topic") or "General")) or "General"
            eval_data = turn.get("evaluation") or {}
            claims = eval_data.get("claims") or []
            verifications = eval_data.get("verifications") or []
            rubric = turn.get("rubric") or {}
            cid = str(rubric.get("concept_id") or "") if isinstance(rubric, dict) else ""

            verif_by_id: dict[str, dict[str, Any]] = {}
            for v in verifications:
                if isinstance(v, dict) and v.get("claim_id"):
                    verif_by_id[str(v["claim_id"])] = v

            turn_chunks = [c for c in (turn.get("context_chunks") or []) if isinstance(c, dict)]
            seen_turn_stmts: set[str] = set()
            for cl in claims:
                if not isinstance(cl, dict):
                    continue
                claim_id = str(cl.get("claim_id") or "")
                stmt = _clean_prose(str(cl.get("statement") or cl.get("quote") or ""))
                if not stmt or is_conversational_filler(stmt) or stmt.lower() in seen_turn_stmts:
                    continue
                seen_turn_stmts.add(stmt.lower())
                category = str(cl.get("category") or "implementation").lower()
                is_retracted = bool(cl.get("is_retracted", False)) or category == "correction"

                v = verif_by_id.get(claim_id, {})
                verdict = str(
                    v.get("verdict") or ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE.value
                )
                raw_cits = v.get("citations") or []
                ev_refs = [
                    r
                    for r in (
                        _format_citation_ref(c)
                        for c in raw_cits
                        if isinstance(c, (dict, EvidenceCitation))
                    )
                    if r is not None
                ]
                upstream_basis = self._resolve_evidence_basis(
                    raw_basis=str(v.get("evidence_basis") or "") or None,
                    verdict=verdict,
                    category=category,
                    citations=raw_cits,
                    is_retracted=is_retracted,
                )
                reasoning = _clean_prose(str(v.get("reasoning") or ""))
                if not reasoning:
                    reasoning = f"Classified as {upstream_basis.replace('_', ' ')}."

                resolved_by = resolved_turns_map.get(idx)
                is_resolved = bool(
                    is_retracted
                    or (
                        verdict == ClaimVerdict.CONTRADICTED.value
                        and (resolved_by is not None or (bool(cid) and cid in resolved_concepts))
                    )
                )
                res_note: str | None = None
                if is_retracted:
                    res_note = (
                        "Candidate retracted or self-corrected this statement within the turn."
                    )
                elif is_resolved and resolved_by is not None:
                    res_note = f"Resolved in follow-up Turn #{resolved_by}."

                all_imp_only = _citations_are_all_import_only(raw_cits, turn_chunks)
                cit_chunk_refs = _citations_to_chunk_refs(raw_cits)
                sub_parts = (
                    split_performance_metric_clauses(stmt)
                    if verdict == ClaimVerdict.SUPPORTED.value
                    else [stmt]
                )

                for part_idx, part_stmt in enumerate(sub_parts):
                    item_basis = upstream_basis
                    item_verdict = verdict
                    item_reasoning = reasoning
                    item_category = category
                    item_ev_refs = _dedup_preserve_order(ev_refs, limit=3)
                    hist_basis: str | None = None
                    assess_note: str | None = None

                    if (
                        verdict == ClaimVerdict.SUPPORTED.value
                        and has_unverified_performance_metric(part_stmt)
                        and not is_metric_literally_in_chunks(part_stmt, cit_chunk_refs)
                    ):
                        item_basis = EvidenceBasis.UNSUPPORTED.value
                        item_verdict = ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE.value
                        item_category = "benchmark"
                        item_ev_refs = []
                        hist_basis = upstream_basis
                        assess_note = (
                            "Current report assessment: quantitative performance, throughput, "
                            "or SLA claim cannot be verified from implementation code alone "
                            "without benchmark or measurement evidence."
                        )
                        item_reasoning = assess_note
                    elif (
                        verdict == ClaimVerdict.SUPPORTED.value
                        and upstream_basis == EvidenceBasis.VERIFIED_IMPLEMENTATION.value
                        and all_imp_only
                    ):
                        hist_basis = upstream_basis
                        if _BEHAVIORAL_CLAIM_RE.search(part_stmt):
                            item_basis = EvidenceBasis.INSUFFICIENT_EVIDENCE.value
                            item_verdict = ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE.value
                            assess_note = (
                                "Current report assessment: cited snippet(s) contain only "
                                "import statements and do not establish runtime behavior."
                            )
                        else:
                            item_basis = EvidenceBasis.REASONABLE_INFERENCE.value
                            assess_note = (
                                "Current report assessment: import statement confirms a "
                                "dependency reference only, not runtime implementation details."
                            )
                        item_reasoning = assess_note

                    sub_id = (
                        f"{claim_id}.{part_idx + 1}"
                        if len(sub_parts) > 1 and claim_id
                        else (claim_id or f"t{seq_turn_num}_{len(items) + 1}")
                    )
                    items.append(
                        ClaimReviewItem(
                            claim_id=sub_id,
                            turn_number=seq_turn_num,
                            topic=topic,
                            statement=part_stmt,
                            category=item_category,
                            evidence_basis=item_basis,
                            verdict=item_verdict,
                            explanation=item_reasoning,
                            evidence_references=item_ev_refs,
                            is_retracted_or_resolved=is_resolved,
                            resolution_note=res_note,
                            historical_evidence_basis=hist_basis,
                            report_assessment_note=assess_note,
                        )
                    )

        return items

    def _build_coverage_and_concepts(
        self,
        turns: list[dict[str, Any]],
        turn_scorecards: list[TurnScorecard],
        blueprint: dict[str, Any] | None,
        memory: dict[str, Any] | None,
        primary_count: int,
        follow_up_count: int,
        resolved_concepts: set[str] | None = None,
        resolved_turns_map: dict[int, int] | None = None,
    ) -> tuple[list[ConceptFinding], list[ConceptFinding], InterviewCoverageAnalysis]:
        """Construct 5-stage blueprint coverage accounting and separate concept strengths/gaps."""
        coverage_map = (memory.get("coverage") or {}) if isinstance(memory, dict) else {}
        bp_concepts = (blueprint.get("concepts") or []) if isinstance(blueprint, dict) else []
        r_concepts = resolved_concepts or set()
        r_turns = resolved_turns_map or {}

        # Map concept_id -> 1-based turns evaluated for that concept
        turns_by_cid: dict[str, list[TurnScorecard]] = {}
        turns_by_topic: dict[str, list[TurnScorecard]] = {}
        for turn, sc in zip(turns, turn_scorecards, strict=True):
            turns_by_topic.setdefault(sc.topic.lower(), []).append(sc)
            rubric = turn.get("rubric") or {}
            if isinstance(rubric, dict) and rubric.get("concept_id"):
                turns_by_cid.setdefault(str(rubric["concept_id"]), []).append(sc)

        concept_strengths: list[ConceptFinding] = []
        concept_gaps: list[ConceptFinding] = []
        stage_summaries: list[StageCoverageSummary] = []
        untested_all: list[str] = []
        explored_all_count = 0

        if bp_concepts:
            concepts_by_stage: dict[str, list[dict[str, Any]]] = {
                s.value: [] for s in HYBRID_STAGE_ORDER
            }
            for c in bp_concepts:
                if isinstance(c, dict):
                    st = str(c.get("stage") or InterviewStage.PROJECT_UNDERSTANDING.value)
                    concepts_by_stage.setdefault(st, []).append(c)

            for stage_enum in HYBRID_STAGE_ORDER:
                s_id = stage_enum.value
                s_label = stage_enum.display_title
                s_concepts = concepts_by_stage.get(s_id, [])

                explored_names: list[str] = []
                untested_names: list[str] = []
                understood_cnt = 0
                partial_cnt = 0

                for c in s_concepts:
                    cid = str(c.get("concept_id") or "")
                    cname = _clean_prose(str(c.get("name") or cid or "Concept"))
                    c_mods = [
                        f"`{m.strip()}`"
                        for m in (c.get("relevant_modules") or [])
                        if isinstance(m, str) and m.strip()
                    ][:3]
                    cov_rec = coverage_map.get(cid) if isinstance(coverage_map, dict) else None
                    matched_scs = turns_by_cid.get(cid) or turns_by_topic.get(cname.lower()) or []

                    c_status = (
                        str(cov_rec.get("status") or "not_explored").lower()
                        if isinstance(cov_rec, dict)
                        else ("explored" if matched_scs else "not_explored")
                    )
                    u_status = (
                        str(cov_rec.get("understanding_status") or "untested").lower()
                        if isinstance(cov_rec, dict)
                        else "untested"
                    )

                    # Untested concepts stay strictly out of weaknesses/gaps
                    if c_status == "not_explored" and not matched_scs:
                        untested_names.append(cname)
                        untested_all.append(f"{cname} ({s_label})")
                        continue

                    explored_names.append(cname)
                    explored_all_count += 1
                    t_nums = [sc.turn_index + 1 for sc in matched_scs]
                    ev_refs = _dedup_preserve_order(
                        [ref for sc in matched_scs for ref in sc.relevant_evidence],
                        limit=3,
                    )
                    avg_sc = (
                        sum(sc.overall_score for sc in matched_scs) / len(matched_scs)
                        if matched_scs
                        else 0.0
                    )
                    unresolved_scs = [
                        sc
                        for sc in matched_scs
                        if sc.incorrect_statements and sc.turn_index not in r_turns
                    ]
                    has_unresolved_incorrect = bool(unresolved_scs) and cid not in r_concepts
                    had_resolved_contradiction = bool(
                        any(sc.incorrect_statements for sc in matched_scs)
                        and not has_unresolved_incorrect
                    )
                    latest_sc = matched_scs[-1] if matched_scs else None
                    remaining_missing = (
                        latest_sc.missing_reasoning
                        if had_resolved_contradiction and latest_sc is not None
                        else [m for sc in matched_scs for m in sc.missing_reasoning]
                    )

                    if (
                        not has_unresolved_incorrect
                        and (
                            u_status in ("confident", "conceptual_only")
                            or (
                                had_resolved_contradiction
                                and latest_sc is not None
                                and latest_sc.overall_score >= 7.0
                            )
                        )
                        and (not matched_scs or avg_sc >= 7.0 or had_resolved_contradiction)
                        and not (had_resolved_contradiction and remaining_missing)
                    ):
                        understood_cnt += 1
                        if had_resolved_contradiction and latest_sc is not None:
                            fu_turn_num = latest_sc.turn_index + 1
                            summary_txt = (
                                f"Clarified accurately in follow-up Turn #{fu_turn_num} "
                                f"after an initial discrepancy (follow-up score "
                                f"{latest_sc.overall_score:.1f}/10)."
                            )
                        elif matched_scs:
                            summary_txt = (
                                f"Demonstrated {u_status.replace('_', ' ')} understanding "
                                f"(score {avg_sc:.1f}/10 across {len(matched_scs)} turn(s))."
                            )
                        else:
                            summary_txt = "Explored with sound demonstrated understanding."
                        concept_strengths.append(
                            ConceptFinding(
                                concept_name=cname,
                                stage=s_label,
                                status="demonstrated",
                                understanding_level=u_status,
                                summary=summary_txt,
                                supporting_modules=c_mods,
                                evidence_references=ev_refs,
                                turn_numbers=t_nums,
                            )
                        )
                    else:
                        partial_cnt += 1
                        gap_reasons: list[str] = []
                        if has_unresolved_incorrect:
                            gap_reasons.append("factual contradiction against codebase evidence")
                        if remaining_missing:
                            gap_reasons.append(remaining_missing[0])
                        else:
                            for sc in matched_scs:
                                if sc.unsupported_claims:
                                    gap_reasons.append(
                                        f"unverified claim: {sc.unsupported_claims[0][:80]}"
                                    )
                                    break
                        summary_txt = (
                            "; ".join(gap_reasons)
                            if gap_reasons
                            else f"Requires deeper verification ({u_status.replace('_', ' ')})."
                        )
                        concept_gaps.append(
                            ConceptFinding(
                                concept_name=cname,
                                stage=s_label,
                                status="gap"
                                if (u_status == "misunderstood" or has_unresolved_incorrect)
                                else "partial",
                                understanding_level=u_status
                                if u_status != "untested"
                                else "partial",
                                summary=summary_txt,
                                supporting_modules=c_mods,
                                evidence_references=ev_refs,
                                turn_numbers=t_nums,
                            )
                        )

                total_s = len(s_concepts)
                exp_s = len(explored_names)
                if total_s == 0:
                    c_stat = (
                        "covered"
                        if s_id == InterviewStage.ADAPTIVE_FOLLOW_UPS.value and follow_up_count > 0
                        else "untested"
                    )
                elif exp_s == 0:
                    c_stat = "untested"
                elif exp_s == total_s:
                    c_stat = "covered"
                else:
                    c_stat = "partially_covered"

                stage_summaries.append(
                    StageCoverageSummary(
                        stage_id=s_id,
                        stage_name=s_label,
                        total_planned_concepts=total_s,
                        explored_concepts=exp_s,
                        understood_concepts=understood_cnt,
                        partial_or_clarification_concepts=partial_cnt,
                        untested_concepts=len(untested_names),
                        coverage_status=c_stat,
                        explored_concept_names=explored_names,
                        untested_concept_names=untested_names,
                    )
                )
        else:
            # Sparse fallback when checkpoint has no serialized blueprint
            for sc in turn_scorecards:
                if sc.overall_score >= 7.0 and not sc.incorrect_statements:
                    concept_strengths.append(
                        ConceptFinding(
                            concept_name=sc.topic,
                            stage="Evaluated Topic",
                            status="demonstrated",
                            understanding_level="conceptual_only"
                            if sc.overall_score < 8.5
                            else "confident",
                            summary=(
                                f"Scored {sc.overall_score:.1f}/10 on Turn #{sc.turn_index + 1}."
                            ),
                            evidence_references=sc.relevant_evidence,
                            turn_numbers=[sc.turn_index + 1],
                        )
                    )
                else:
                    concept_gaps.append(
                        ConceptFinding(
                            concept_name=sc.topic,
                            stage="Evaluated Topic",
                            status="gap" if sc.incorrect_statements else "partial",
                            understanding_level="partial",
                            summary=(
                                sc.incorrect_statements[0]
                                if sc.incorrect_statements
                                else (
                                    sc.missing_reasoning[0]
                                    if sc.missing_reasoning
                                    else f"Scored {sc.overall_score:.1f}/10."
                                )
                            ),
                            evidence_references=sc.relevant_evidence,
                            turn_numbers=[sc.turn_index + 1],
                        )
                    )

        total_planned = len(bp_concepts)
        untested_cnt = max(0, total_planned - explored_all_count)
        session_comp = (
            f"Completed {primary_count} primary question(s) and {follow_up_count} adaptive "
            f"follow-up(s) ({len(turns)} evaluated response(s) total)."
        )
        cov_note = (
            f"Explored {explored_all_count} of {total_planned} planned blueprint concept(s); "
            f"{untested_cnt} concept(s) were not reached within the interview turn budget "
            "and are NOT counted as candidate weaknesses."
            if total_planned > 0
            else (
                "No separate blueprint metadata recorded; coverage reflects evaluated turn "
                "topics only."
            )
        )

        coverage_analysis = InterviewCoverageAnalysis(
            stages=stage_summaries,
            total_planned_concepts=total_planned,
            explored_concepts_count=explored_all_count,
            untested_concepts_count=untested_cnt,
            untested_concepts=untested_all,
            session_completion_summary=session_comp,
            coverage_note=cov_note,
        )
        return concept_strengths, concept_gaps, coverage_analysis

    def _generate_retry_questions(
        self,
        repo_id: str,
        weak_topics: list[str],
        discrepancies: list[DiscrepancyExplanation],
        turn_scorecards: list[TurnScorecard] | None = None,
        difficulty: str = "medium",
        blueprint: dict[str, Any] | None = None,
    ) -> list[RetryPracticeQuestion]:
        """Generate targeted non-verbatim practice drills for gaps, or extensions if strong."""
        questions: list[RetryPracticeQuestion] = []
        q_idx = 1
        sc_by_topic: dict[str, TurnScorecard] = {}
        for sc in turn_scorecards or []:
            sc_by_topic.setdefault(sc.topic, sc)

        # Priority 1: Address unresolved codebase discrepancies (never drill resolved ones)
        unresolved_discs = [d for d in discrepancies if not d.is_resolved]
        for disc in unresolved_discs:
            ref_file = (
                disc.citation.file_path
                if disc.citation and disc.citation.file_path != "unknown"
                else None
            )
            diff_level = "medium" if disc.severity == DiscrepancySeverity.MODERATE else "senior"
            c_desc = f"`{ref_file}`" if ref_file else "the source code"
            orig_sc = sc_by_topic.get(disc.topic)
            turn_num = disc.turn_number

            prompt = (
                f"In `{repo_id}`, explain how `{disc.topic}` actually works in practice given "
                f"`{disc.codebase_reality}`, and contrast that with initial assumptions."
            )
            if orig_sc and orig_sc.question.strip().lower() == prompt.strip().lower():
                prompt = (
                    f"Walk through the actual control flow in {c_desc} for `{disc.topic}` "
                    f"showing `{disc.codebase_reality}`."
                )

            questions.append(
                RetryPracticeQuestion(
                    question_id=f"retry_{q_idx}",
                    topic=disc.topic,
                    target_weakness=f"Codebase discrepancy: {disc.candidate_assertion[:80]}",
                    prompt=prompt,
                    difficulty=diff_level,
                    hint=f"Review {c_desc}. Notice how {disc.codebase_reality} operates.",
                    code_reference_file=ref_file,
                    target_concept=disc.topic,
                    reason_for_retry=(
                        f"Turn #{turn_num} contained an assertion differing from verified code."
                    ),
                    relevant_turn_number=turn_num,
                    expected_learning_objective=(
                        f"Accurately trace {disc.codebase_reality} directly from {c_desc}."
                    ),
                    is_extension_question=False,
                )
            )
            q_idx += 1

        # Priority 2: Address weak topics lacking unresolved discrepancies
        covered_topics = {disc.topic for disc in unresolved_discs}
        resolved_topics = {disc.topic for disc in discrepancies if disc.is_resolved}
        for topic in weak_topics:
            if topic in covered_topics:
                continue
            topic_scs = [sc for sc in (turn_scorecards or []) if sc.topic == topic]
            latest_sc = topic_scs[-1] if topic_scs else None
            if topic in resolved_topics and latest_sc and latest_sc.overall_score >= 7.0:
                if not latest_sc.missing_reasoning:
                    continue
            orig_sc = latest_sc or sc_by_topic.get(topic)
            turn_num = orig_sc.turn_index + 1 if orig_sc else 1
            ref_file = None
            if orig_sc and orig_sc.relevant_evidence:
                m = re.search(r"`([^`]+)`", orig_sc.relevant_evidence[0])
                if m:
                    ref_file = m.group(1)

            focus_gap = (
                orig_sc.missing_reasoning[0].rstrip(".")
                if orig_sc and orig_sc.missing_reasoning
                else f"concrete mechanics, boundaries, and failure behavior of {topic}"
            )
            prompt = (
                f"Without repeating earlier points, trace how `{topic}` in `{repo_id}` handles "
                f"{focus_gap}. What concrete inputs or failure cases matter most?"
            )
            hint_target = f"`{ref_file}`" if ref_file else topic
            questions.append(
                RetryPracticeQuestion(
                    question_id=f"retry_{q_idx}",
                    topic=topic,
                    target_weakness=f"Knowledge gaps and shallow answers in {topic}",
                    prompt=prompt,
                    difficulty=difficulty or "medium",
                    hint=f"Inspect {hint_target} to trace data flow and error handling.",
                    code_reference_file=ref_file,
                    target_concept=topic,
                    reason_for_retry=(
                        f"Turn #{turn_num} left key reasoning or repository details incomplete."
                    ),
                    relevant_turn_number=turn_num,
                    expected_learning_objective=(
                        f"Demonstrate complete technical reasoning around {focus_gap}."
                    ),
                    is_extension_question=False,
                )
            )
            q_idx += 1

        # Priority 3: Only if no discrepancies/weak topics occurred, generate extension drills
        if not questions and turn_scorecards:
            candidate_scs = sorted(turn_scorecards, key=lambda s: (s.overall_score, s.turn_index))[
                :2
            ]
            for ext_idx, sc in enumerate(candidate_scs):
                ref_file = None
                if sc.relevant_evidence:
                    m = re.search(r"`([^`]+)`", sc.relevant_evidence[0])
                    if m:
                        ref_file = m.group(1)
                hint_ref = f"`{ref_file}`" if ref_file else sc.topic
                topic_l = sc.topic.lower()
                if "purpose" in topic_l or "problem" in topic_l or "value" in topic_l:
                    prompt = (
                        f"Extension drill on `{sc.topic}` in `{repo_id}`: compare this project's "
                        "scope against a typical generic alternative and explain which user "
                        "workflow constraint shaped its boundaries."
                    )
                    obj_text = "Connect user workflow constraints cleanly to architectural scope."
                    reason_text = (
                        f"You explained Turn #{sc.turn_index + 1} soundly "
                        f"({sc.overall_score:.1f}/10); this extends into scope trade-offs."
                    )
                elif ext_idx % 2 == 1:
                    prompt = (
                        f"Extension drill on `{sc.topic}` in `{repo_id}`: walk through the "
                        f"design trade-offs introduced by `{sc.topic}` and what breaks first if "
                        "its key assumptions change."
                    )
                    obj_text = "Articulate design trade-offs and assumption boundaries."
                    reason_text = (
                        f"You answered Turn #{sc.turn_index + 1} soundly "
                        f"({sc.overall_score:.1f}/10); this probes alternative design trade-offs."
                    )
                else:
                    prompt = (
                        f"Extension drill on `{sc.topic}` in `{repo_id}`: if an upstream "
                        f"dependency fails or load increases sharply, how does `{sc.topic}` "
                        "degrade and which constraint becomes the bottleneck?"
                    )
                    obj_text = "Analyze bottlenecks and failure handling."
                    reason_text = (
                        f"You answered Turn #{sc.turn_index + 1} soundly "
                        f"({sc.overall_score:.1f}/10); this probes failure boundaries."
                    )
                questions.append(
                    RetryPracticeQuestion(
                        question_id=f"retry_{q_idx}",
                        topic=sc.topic,
                        target_weakness="Architectural extension beyond initial question scope",
                        prompt=prompt,
                        difficulty="senior" if sc.overall_score >= 8.0 else "medium",
                        hint=f"Revisit {hint_ref} focusing on boundaries and constraints.",
                        code_reference_file=ref_file,
                        target_concept=sc.topic,
                        reason_for_retry=reason_text,
                        relevant_turn_number=sc.turn_index + 1,
                        expected_learning_objective=obj_text,
                        is_extension_question=True,
                    )
                )
                q_idx += 1

            # Also offer one extension prompt from an unexplored high-priority blueprint concept
            if len(questions) < 2 and isinstance(blueprint, dict):
                explored_topics = {sc.topic.lower() for sc in turn_scorecards}
                for raw_c in blueprint.get("concepts") or []:
                    if not isinstance(raw_c, dict):
                        continue
                    cname = _clean_prose(str(raw_c.get("name") or ""))
                    if (
                        cname
                        and cname.lower() not in explored_topics
                        and int(raw_c.get("priority", 2)) == 1
                    ):
                        mods = [
                            str(m)
                            for m in raw_c.get("relevant_modules") or []
                            if isinstance(m, str) and m.strip()
                        ]
                        ref_f = mods[0] if mods else None
                        mod_desc = ", ".join(f"`{m}`" for m in mods[:2]) or cname
                        questions.append(
                            RetryPracticeQuestion(
                                question_id=f"retry_{q_idx}",
                                topic=cname,
                                target_weakness="Unexplored high-priority blueprint concept",
                                prompt=(
                                    f"Prepare an explanation of `{cname}` in `{repo_id}`: what is "
                                    f"its role, how do {mod_desc} interact, and what failure case "
                                    "must it handle?"
                                ),
                                difficulty="medium",
                                hint=f"Start by reading {f'`{ref_f}`' if ref_f else cname}.",
                                code_reference_file=ref_f,
                                target_concept=cname,
                                reason_for_retry=(
                                    "This core area fell outside the interview's turn budget."
                                ),
                                relevant_turn_number=len(turn_scorecards),
                                expected_learning_objective=(
                                    f"Connect `{cname}` cleanly to the overall architecture."
                                ),
                                is_extension_question=True,
                            )
                        )
                        break

        return questions

    def _aggregate_strengths_and_gaps(
        self,
        turns: list[dict[str, Any]],
        topic_breakdowns: list[TopicPerformance],
        discrepancies: list[DiscrepancyExplanation],
        turn_scorecards: list[TurnScorecard] | None = None,
        total_evaluated: int | None = None,
    ) -> tuple[list[str], list[str]]:
        """Consolidate grounded technical strengths and gaps without inflating single-turn depth."""
        strengths: list[str] = []
        gaps: list[str] = []
        total_n = total_evaluated if total_evaluated is not None else len(turns)

        for tb in topic_breakdowns:
            if tb.status == "proficient":
                if total_n <= 3 or tb.turns_count == 1 or tb.average_score < 8.5:
                    strengths.append(
                        f"Demonstrated sound explanation of {tb.topic_name} "
                        f"(scored {tb.average_score:.1f}/10 across {tb.turns_count} turn"
                        f"{'s' if tb.turns_count != 1 else ''})"
                    )
                else:
                    strengths.append(
                        f"Strong consistent grasp of {tb.topic_name} "
                        f"(scored {tb.average_score:.1f}/10 across {tb.turns_count} turns)"
                    )
            else:
                gaps.append(
                    f"Needs improvement in {tb.topic_name} (scored {tb.average_score:.1f}/10)"
                )

        if turn_scorecards:
            for sc in turn_scorecards:
                for s in sc.key_strengths:
                    if s and s not in strengths and len(strengths) < 5:
                        strengths.append(s)
                for w in sc.missing_reasoning:
                    if w and w not in gaps and len(gaps) < 5:
                        gaps.append(w)
        else:
            for turn in turns:
                ev = turn.get("evaluation") or {}
                for s in ev.get("strengths", []):
                    cs = _clean_prose(str(s))
                    if cs and cs not in strengths and len(strengths) < 5:
                        strengths.append(cs)
                for w in ev.get("weaknesses", []):
                    cw = _clean_prose(str(w))
                    if cw and cw not in gaps and len(gaps) < 5:
                        gaps.append(cw)

        for d in discrepancies:
            if d.is_resolved:
                continue
            gap_desc = f"Contradicted codebase reality in {d.topic}: {d.candidate_assertion}"
            if gap_desc not in gaps and len(gaps) < 6:
                gaps.append(gap_desc)

        if not strengths:
            strengths.append(
                "Engaged with interview questions and attempted technical explanations."
            )
        if not gaps:
            gaps.append(
                "Continue deepening code-level explanations across failure modes and new modules."
            )

        return strengths[:5], gaps[:5]

    def _build_stage_specific_exercise(
        self,
        stage_label: str,
        concept_name: str,
        summary_gap: str,
        mods: list[str],
        already_understood: str | None = None,
    ) -> tuple[str, str]:
        """Build a concrete, stage-appropriate revision exercise and observable goal."""
        stage_low = (stage_label or "").lower()
        mod_txt = ", ".join(f"`{m}`" for m in mods[:2]) or f"`{concept_name}`"
        understood_prefix = (
            f"Building on what you explained ({already_understood.rstrip('.')}), "
            if already_understood
            else ""
        )

        if "project understanding" in stage_low or "purpose" in concept_name.lower():
            exercise = (
                f"{understood_prefix}practice explaining `{concept_name}` in 45 seconds: "
                "identify the intended user, describe the original workflow problem, and state "
                "how this repository improves existing alternatives."
            )
            goal = (
                f"Deliver a concise 45-second pitch linking target users, problem, and core value "
                f"for `{concept_name}`."
            )
            return exercise, goal

        if "system architecture" in stage_low:
            exercise = (
                f"{understood_prefix}trace one end-to-end request across {mod_txt}: identify "
                "where input validation, business logic, and persistent storage boundaries sit."
            )
            goal = (
                f"Map request lifecycle, component responsibilities, and storage boundaries across "
                f"{mod_txt}."
            )
            return exercise, goal

        if "engineering decision" in stage_low or "decision" in concept_name.lower():
            exercise = (
                f"{understood_prefix}compare the chosen `{concept_name}` design against one "
                "realistic alternative, naming the constraint it optimizes and one limit."
            )
            goal = (
                f"Justify `{concept_name}` with explicit constraints, rejected alternatives, and "
                "practical trade-offs."
            )
            return exercise, goal

        if "implementation" in stage_low:
            exercise = (
                f"{understood_prefix}walk through the key functions and control flow in {mod_txt}, "
                f"focusing on the gap: {summary_gap.rstrip('.')}."
            )
            goal = f"Cite exact functions, data structures, and failure behavior in {mod_txt}."
            return exercise, goal

        exercise = (
            f"{understood_prefix}revisit {mod_txt} to resolve `{summary_gap.rstrip('.')}` "
            "with direct code-level evidence."
        )
        goal = f"Resolve `{concept_name}` with concrete repository evidence."
        return exercise, goal

    def _build_revision_roadmap(
        self,
        discrepancies: list[DiscrepancyExplanation],
        concept_gaps: list[ConceptFinding],
        claim_reviews: list[ClaimReviewItem],
        weak_topics: list[str],
        coverage_analysis: InterviewCoverageAnalysis,
        blueprint: dict[str, Any] | None,
        turn_scorecards: list[TurnScorecard] | None = None,
        concept_strengths: list[ConceptFinding] | None = None,
    ) -> list[RevisionRoadmapItem]:
        """Build a deduplicated, prioritized study roadmap anchored in repo files and stages."""
        items: list[RevisionRoadmapItem] = []
        seen_topics: set[str] = set()
        prio = 1

        sc_by_topic: dict[str, TurnScorecard] = {}
        for sc in turn_scorecards or []:
            sc_by_topic[sc.topic.lower()] = sc
        strength_by_topic: dict[str, str] = {}
        for cs in concept_strengths or []:
            strength_by_topic[cs.concept_name.lower()] = cs.summary

        # 1. Unresolved material contradictions strictly first (resolved contradictions excluded)
        for disc in sorted(
            [d for d in discrepancies if not d.is_resolved],
            key=lambda d: d.turn_number,
        ):
            key = disc.topic.lower()
            if key in seen_topics:
                continue
            seen_topics.add(key)
            files = (
                [disc.citation.file_path]
                if disc.citation and disc.citation.file_path != "unknown"
                else []
            )
            items.append(
                RevisionRoadmapItem(
                    priority=prio,
                    topic_or_concept=disc.topic,
                    why_it_matters=(
                        f"Unresolved contradiction from Turn #{disc.turn_number}: "
                        f"actual codebase shows '{disc.codebase_reality}'."
                    ),
                    target_files_or_modules=files,
                    what_to_review_and_practice=disc.remediation_advice,
                    verification_goal=f"Explain '{disc.codebase_reality}' cleanly from code.",
                )
            )
            prio += 1

        # 2. Demonstrated misunderstandings & partial concept understanding (stage-specific)
        ordered_gaps = sorted(
            concept_gaps,
            key=lambda cg: 0 if cg.status == "gap" else 1,
        )
        for cg in ordered_gaps:
            key = cg.concept_name.lower()
            if key in seen_topics:
                continue
            seen_topics.add(key)
            mods = [m.strip("`") for m in cg.supporting_modules]
            u_label = cg.understanding_level.replace("_", " ")
            matched_sc = sc_by_topic.get(key)
            understood_hint = (
                matched_sc.explained_correctly[0]
                if matched_sc and matched_sc.explained_correctly
                else strength_by_topic.get(key)
            )
            exercise, goal = self._build_stage_specific_exercise(
                stage_label=cg.stage,
                concept_name=cg.concept_name,
                summary_gap=cg.summary,
                mods=mods,
                already_understood=understood_hint,
            )
            items.append(
                RevisionRoadmapItem(
                    priority=prio,
                    topic_or_concept=cg.concept_name,
                    why_it_matters=f"Assessed as {u_label}: {cg.summary}",
                    target_files_or_modules=mods,
                    what_to_review_and_practice=exercise,
                    verification_goal=goal,
                )
            )
            prio += 1

        # 3. Relevant unsupported technical claims (skipping conversational filler)
        for cr in claim_reviews:
            if is_conversational_filler(cr.statement):
                continue
            if cr.evidence_basis in (
                EvidenceBasis.UNSUPPORTED.value,
                EvidenceBasis.INSUFFICIENT_EVIDENCE.value,
            ):
                key = cr.topic.lower()
                if key in seen_topics:
                    continue
                seen_topics.add(key)
                matched_sc = sc_by_topic.get(key)
                ref_mods: list[str] = []
                if matched_sc:
                    for ev in matched_sc.relevant_evidence:
                        m = re.search(r"`([^`]+)`", ev)
                        if m and m.group(1) not in ref_mods:
                            ref_mods.append(m.group(1))
                mod_desc = ", ".join(f"`{m}`" for m in ref_mods[:2]) or f"`{cr.topic}`"
                items.append(
                    RevisionRoadmapItem(
                        priority=prio,
                        topic_or_concept=cr.topic,
                        why_it_matters=(
                            f"Turn #{cr.turn_number} included an unverified assertion: "
                            f"'{cr.statement[:90]}'."
                        ),
                        target_files_or_modules=ref_mods[:3],
                        what_to_review_and_practice=(
                            f"Verify the assertion directly against {mod_desc} and separate "
                            "observed implementation from assumptions."
                        ),
                        verification_goal=(
                            f"Ground claims about `{cr.topic}` in verified files or symbols."
                        ),
                    )
                )
                prio += 1

        # 4. Weak topics fallback (excluding topics already resolved in follow-ups)
        resolved_topics = {d.topic.lower() for d in discrepancies if d.is_resolved}
        for wt in weak_topics:
            key = wt.lower()
            if key in seen_topics or key in resolved_topics:
                continue
            seen_topics.add(key)
            items.append(
                RevisionRoadmapItem(
                    priority=prio,
                    topic_or_concept=wt,
                    why_it_matters=(
                        f"Scored below proficiency threshold ({PASSING_TOPIC_THRESHOLD:.1f}/10)."
                    ),
                    target_files_or_modules=[],
                    what_to_review_and_practice=(
                        f"Review primary responsibilities and failure cases of `{wt}`."
                    ),
                    verification_goal=f"Reach confident codebase-grounded explanation of `{wt}`.",
                )
            )
            prio += 1

        # 5. Untested blueprint priorities (kept clearly separated as unexplored extensions)
        if len(items) < 5 and isinstance(blueprint, dict):
            for raw_c in blueprint.get("concepts") or []:
                if len(items) >= 5:
                    break
                if not isinstance(raw_c, dict):
                    continue
                cname = _clean_prose(str(raw_c.get("name") or ""))
                if not cname or cname.lower() in seen_topics:
                    continue
                if any(cname in u for u in coverage_analysis.untested_concepts):
                    seen_topics.add(cname.lower())
                    mods = [
                        str(m)
                        for m in raw_c.get("relevant_modules") or []
                        if isinstance(m, str) and m.strip()
                    ][:3]
                    st_label = _stage_label(str(raw_c.get("stage") or ""))
                    exercise, goal = self._build_stage_specific_exercise(
                        stage_label=st_label,
                        concept_name=cname,
                        summary_gap="unexplored during interview turn budget",
                        mods=mods,
                    )
                    items.append(
                        RevisionRoadmapItem(
                            priority=prio,
                            topic_or_concept=f"{cname} (Unexplored Area)",
                            why_it_matters=(
                                "Outside this session's turn budget (not a demonstrated weakness); "
                                "prepare for deeper follow-ups."
                            ),
                            target_files_or_modules=mods,
                            what_to_review_and_practice=exercise,
                            verification_goal=goal,
                        )
                    )
                    prio += 1

        return items[:6]

    def _build_executive_assessment(
        self,
        repo_id: str,
        interview_type: str,
        difficulty: str,
        primary_count: int,
        follow_up_count: int,
        total_evaluated: int,
        overall_score: float,
        blueprint: dict[str, Any] | None,
        coverage_analysis: InterviewCoverageAnalysis,
        key_strengths: list[str],
        discrepancies: list[DiscrepancyExplanation],
        concept_gaps: list[ConceptFinding],
        revision_roadmap: list[RevisionRoadmapItem],
    ) -> ExecutiveAssessment:
        """Build structured, honest coaching overview distinguishing scope from weaknesses."""
        proj_name = (
            _clean_prose(str(blueprint.get("project_name") or ""))
            if isinstance(blueprint, dict)
            else ""
        )
        proj_purpose = (
            _clean_prose(str(blueprint.get("project_purpose") or ""))
            if isinstance(blueprint, dict)
            else ""
        ) or None
        repo_identity = (
            f"{repo_id} ({proj_name})"
            if proj_name and proj_name.lower() not in repo_id.lower()
            else repo_id
        )

        total_planned = coverage_analysis.total_planned_concepts
        explored_cnt = coverage_analysis.explored_concepts_count
        is_limited = primary_count <= 4 or (
            total_planned > 0 and explored_cnt < (total_planned / 2.0)
        )

        limitations: list[str] = []
        if primary_count <= 4:
            limitations.append(
                f"Short assessment scope: {primary_count} primary question(s) evaluated "
                f"(plus {follow_up_count} follow-up(s)); conclusions reflect explored areas only."
            )
        if total_planned > 0 and coverage_analysis.untested_concepts_count > 0:
            untested_n = coverage_analysis.untested_concepts_count
            limitations.append(
                f"{untested_n} of {total_planned} planned blueprint concepts remain untested."
            )
        if isinstance(blueprint, dict):
            for unk in (blueprint.get("known_limitations_and_unknowns") or [])[:2]:
                clean_unk = _clean_prose(str(unk))
                if clean_unk:
                    limitations.append(clean_unk)

        unresolved_disc = [d for d in discrepancies if not d.is_resolved]
        if unresolved_disc:
            top_opp = (
                f"Resolve factual discrepancy in `{unresolved_disc[0].topic}` regarding "
                f"'{unresolved_disc[0].codebase_reality}'."
            )
        elif concept_gaps:
            top_opp = (
                f"Deepen technical precision on `{concept_gaps[0].concept_name}` "
                f"({concept_gaps[0].summary})."
            )
        elif is_limited and coverage_analysis.untested_concepts:
            top_opp = (
                f"Expand practice beyond initial questions to cover untested areas such as "
                f"{coverage_analysis.untested_concepts[0]}."
            )
        else:
            top_opp = (
                "Continue practicing code-level execution walkthroughs and failure-mode trade-offs."
            )

        next_priority = (
            f"{revision_roadmap[0].topic_or_concept}: "
            f"{revision_roadmap[0].what_to_review_and_practice}"
            if revision_roadmap
            else top_opp
        )

        return ExecutiveAssessment(
            repository_identity=repo_identity,
            project_purpose=proj_purpose,
            interview_type=interview_type,
            difficulty=difficulty,
            primary_questions_count=primary_count,
            follow_up_questions_count=follow_up_count,
            total_evaluated_answers=total_evaluated,
            overall_official_score=overall_score,
            demonstrated_strengths=key_strengths[:4],
            top_improvement_opportunity=top_opp,
            coverage_limitations=limitations,
            recommended_next_priority=next_priority,
            is_limited_scope=is_limited,
        )

    def _build_executive_summary(
        self,
        repo_id: str,
        total_turns: int,
        overall_score: float,
        band: PerformanceBand,
        strong_topics: list[str],
        weak_topics: list[str],
        discrepancies_count: int,
        primary_count: int = 0,
        follow_up_count: int = 0,
        coverage_analysis: InterviewCoverageAnalysis | None = None,
        is_limited_scope: bool = False,
    ) -> str:
        """Construct an accurate, non-exaggerated coaching narrative summary."""
        strong_str = (
            f"Sound explanations were demonstrated in {', '.join(strong_topics)}."
            if strong_topics
            else ""
        )
        weak_str = (
            f"Key areas needing deeper practice include {', '.join(weak_topics)}."
            if weak_topics
            else ""
        )
        t_suffix = "s" if total_turns != 1 else ""
        disc_suffix = "s were" if discrepancies_count != 1 else " was"
        disc_str = (
            f" {discrepancies_count} codebase contradiction{disc_suffix} "
            "detected against repository implementation."
            if discrepancies_count > 0
            else ""
        )
        scope_str = ""
        if is_limited_scope and coverage_analysis and coverage_analysis.total_planned_concepts > 0:
            untested_n = coverage_analysis.untested_concepts_count
            scope_str = (
                f" Because this session covered {primary_count} primary question(s) "
                f"({coverage_analysis.explored_concepts_count} of "
                f"{coverage_analysis.total_planned_concepts} planned concepts), "
                f"{untested_n} remaining blueprint areas stay untested."
            )
        elif is_limited_scope:
            scope_str = (
                f" Given the {primary_count}-question scope, "
                "results reflect only the explored topics."
            )

        if band == PerformanceBand.EXCEPTIONAL:
            lead = (
                "Candidate demonstrated strong codebase-grounded understanding across evaluated "
                f"scope for '{repo_id}' over {total_turns} evaluated turn{t_suffix}"
                if is_limited_scope
                else "Candidate demonstrated comprehensive architectural and codebase mastery "
                f"for '{repo_id}' across {total_turns} evaluated turn{t_suffix}"
            )
            return (
                f"{lead}. Overall official score: {overall_score:.1f}/10 "
                f"({band.value.capitalize()}). {strong_str}{disc_str}{scope_str}"
            ).strip()
        elif band == PerformanceBand.PROFICIENT:
            return (
                f"Candidate exhibited solid technical proficiency in the explored areas of "
                f"'{repo_id}' across {total_turns} turn{t_suffix} ({primary_count} primary, "
                f"{follow_up_count} follow-up), achieving {overall_score:.1f}/10 "
                f"({band.value.capitalize()}). {strong_str} {weak_str}{disc_str}{scope_str}"
            ).strip()
        elif band == PerformanceBand.DEVELOPING:
            return (
                f"Candidate showed developing conceptual familiarity with '{repo_id}' "
                f"({overall_score:.1f}/10, {band.value.capitalize()}), with gaps in "
                f"implementation precision and supporting evidence. "
                f"{weak_str}{disc_str}{scope_str}"
            ).strip()
        else:
            return (
                f"Candidate struggled to explain the tested components and mechanics of "
                f"'{repo_id}', scoring {overall_score:.1f}/10 ({band.value.capitalize()}). "
                f"{weak_str}{disc_str}{scope_str}"
            ).strip()

    def _build_actionable_recommendations(
        self,
        weak_topics: list[str],
        discrepancies: list[DiscrepancyExplanation],
        growth_areas: list[str],
        revision_roadmap: list[RevisionRoadmapItem] | None = None,
    ) -> list[str]:
        """Generate distinct self-study recommendations without repeating roadmap prose verbatim."""
        recs: list[str] = []
        roadmap_texts = {
            r.what_to_review_and_practice.strip().lower()
            for r in (revision_roadmap or [])
            if r.what_to_review_and_practice
        }
        resolved_topics = {d.topic for d in discrepancies if d.is_resolved}

        for d in discrepancies:
            if not d.is_resolved and d.citation and d.citation.file_path != "unknown":
                recs.append(
                    f"Reconcile `{d.topic}` against `{d.citation.file_path}` "
                    "before your next session."
                )

        for t in weak_topics:
            if t not in resolved_topics:
                recs.append(
                    f"Prepare a concise walkthrough of `{t}` citing exact entrypoints and outputs."
                )

        if revision_roadmap:
            for r_item in revision_roadmap:
                if len(recs) >= 4:
                    break
                if (
                    r_item.verification_goal
                    and r_item.verification_goal.lower() not in roadmap_texts
                ):
                    recs.append(f"{r_item.topic_or_concept}: {r_item.verification_goal}")

        for g in growth_areas:
            if len(recs) < 4 and g.strip().lower() not in roadmap_texts:
                recs.append(f"Focus next practice on: {g}")

        if not recs:
            recs = [
                "Practice 45-second problem-and-architecture summaries backed by concrete files.",
                "Review error handling, timeouts, and trade-offs across untested modules.",
            ]

        return _dedup_preserve_order(recs, limit=5)

    def _build_empty_report(
        self,
        interview_id: str,
        repo_id: str,
        candidate_id: str | None,
        created_at: str,
        completed_at: str,
        interview_type: str = "general",
        difficulty: str = "medium",
        blueprint: dict[str, Any] | None = None,
        repository_version: dict[str, Any] | None = None,
    ) -> ComprehensiveReport:
        """Construct a safe default report when no turns were completed."""
        _, _, coverage = self._build_coverage_and_concepts(
            turns=[],
            turn_scorecards=[],
            blueprint=blueprint,
            memory=None,
            primary_count=0,
            follow_up_count=0,
        )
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
            report_version="8e.1",
            interview_type=interview_type,
            difficulty=difficulty,
            primary_questions_count=0,
            follow_up_questions_count=0,
            repository_version=repository_version or {},
            executive_assessment=ExecutiveAssessment(
                repository_identity=repo_id,
                interview_type=interview_type,
                difficulty=difficulty,
                primary_questions_count=0,
                follow_up_questions_count=0,
                total_evaluated_answers=0,
                overall_official_score=0.0,
                coverage_limitations=["No turns were evaluated in this session."],
                recommended_next_priority="Start and submit answers to at least one question.",
                is_limited_scope=True,
            ),
            coverage_analysis=coverage,
        )


class MockReportSynthesizer(DeterministicReportSynthesizer):
    """Mock synthesizer for testing and deterministic baseline simulations."""

    def __init__(self, override_report: ComprehensiveReport | None = None) -> None:
        self.override_report = override_report

    def synthesize_from_state(
        self, state: Mapping[str, Any] | dict[str, Any]
    ) -> ComprehensiveReport:
        """Return override report if set; otherwise delegate to full state synthesis."""
        if self.override_report is not None:
            return self.override_report
        return super().synthesize_from_state(state)

    def synthesize_report(
        self,
        interview_id: str,
        repo_id: str,
        turns: list[dict[str, Any]],
        candidate_id: str | None = None,
        created_at: str | None = None,
        completed_at: str | None = None,
        interview_type: str | None = None,
        difficulty: str | None = None,
        blueprint: dict[str, Any] | None = None,
        memory: dict[str, Any] | None = None,
        repository_version: dict[str, Any] | None = None,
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
            interview_type=interview_type,
            difficulty=difficulty,
            blueprint=blueprint,
            memory=memory,
            repository_version=repository_version,
        )
