"""Conversational question generator, validator, rubric builder, and safe fallback."""

import asyncio
import atexit
import logging
import re
import time
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any, cast

from backend.app.core.config import settings
from backend.app.intelligence.blueprint import (
    BlueprintConcept,
    InterviewBlueprint,
    InterviewStage,
)
from backend.app.intelligence.coverage import ConceptStatus, UnderstandingStatus
from backend.app.intelligence.diversity import (
    InvestigationAngle,
    compute_objective_similarity,
)
from backend.app.intelligence.memory import (
    ConversationMemoryController,
    resolve_question_concept_alignment,
)
from backend.app.intelligence.question_models import (
    BoundedClaimItem,
    BoundedEvidenceItem,
    BoundedTurnSummary,
    FollowUpType,
    GeneratedQuestionPayload,
    GenerationMetrics,
    QuestionGenerationContext,
    QuestionValidationResult,
)
from backend.app.intelligence.question_prompts import format_generation_prompt
from backend.app.interview.engine.models import (
    ContextChunkRef,
    EvaluationRubric,
    infer_question_dimension_policy,
)
from backend.app.llm.base import BaseLLMProvider
from backend.app.llm.models import LLMRequest

logger = logging.getLogger(__name__)

_FILE_PATH_RE = re.compile(
    r"(?:`([a-zA-Z0-9_./\\-]+\.[a-zA-Z0-9]{1,8})`|(?<![a-zA-Z0-9_./])"
    r"([a-zA-Z0-9_-]+(?:/[a-zA-Z0-9_.-]+)+\.(?:py|ts|tsx|js|jsx|sql|json|yaml|yml|toml|md)))"
)

_LEAKED_INTERNAL_TERMS: tuple[str, ...] = (
    "untrusted_repo_data",
    "untrusted_interview_data",
    "repo_knowledge_start",
    "evidence_chunks_start",
    "conversation_history_start",
    "generatedquestionpayload",
    "conceptcoveragetracker",
    "adaptiveprogressioncontroller",
    "progressiondecision",
    "ignore previous instructions",
    "system_instruction",
    "gemini_api_key",
    "aiza",
)

_INTERNAL_FRAMEWORK_MENTIONS: tuple[str, ...] = (
    "interviewblueprint",
    "phase 7c",
    "phase 7d",
    "rubric score",
    "overall_score",
    "follow_up_count",
)

_INTERNAL_STAGE_RE = re.compile(r"\bstage_[1-5]_[a-z_]+\b", re.IGNORECASE)
_INTERNAL_CONCEPT_PREFIX_RE = re.compile(r"\bstage[1-5]_[a-z0-9_]+\b", re.IGNORECASE)
_INTERNAL_EVIDENCE_ID_RE = re.compile(r"\bev_\d+\b", re.IGNORECASE)
_INTERNAL_NUMBERING_RE = re.compile(
    r"(?:\(\s*#\d+\s*\)|following up\s*(?:\(|#|\d))",
    re.IGNORECASE,
)
_INTERNAL_FIELD_TOKENS: frozenset[str] = frozenset(
    {
        "turn_index",
        "follow_up_type",
        "concept_id",
        "investigation_angle",
        "expected_understanding",
        "grounding_assessment",
        "understanding_status",
        "revisit_reason",
        "evidence_ids_used",
        "referenced_turn_ids",
        "question_intent",
        "discrepancy_id",
        "unverified_insufficient_evidence",
        "is_sparse_fallback",
        "codebase_grounding",
        "technical_accuracy",
        "implementation_depth",
        "architectural_clarity",
        "edge_case_awareness",
    }
)
_INVESTIGATION_ANGLE_TOKENS: frozenset[str] = frozenset(a.value for a in InvestigationAngle)

_HYPOTHETICAL_FRAMING_RE = re.compile(
    r"\b(?:suppose|imagine|what if|hypothetical(?:ly)?|assuming|"
    r"could this scale|if you (?:were to|had to|added|migrated|switched|replaced|"
    r"introduced)|how would you (?:adapt|scale|handle|evolve|migrate))\b",
    re.IGNORECASE,
)
_NEUTRAL_EXISTENCE_RE = re.compile(
    r"\b(?:do you use|does (?:it|this|the [a-z_]+) use|is there any|are you using|whether)\b",
    re.IGNORECASE,
)
_CANDIDATE_ATTRIBUTION_RE = re.compile(
    r"\b(?:earlier you|you mentioned|you noted|you claimed|you stated|"
    r"you described|you suggested|you argued|your claim)\b",
    re.IGNORECASE,
)
_BENCHMARK_ASSERTION_RE = re.compile(
    r"\b(?:\d+(?:\.\d+)?\s*(?:ms|sec|seconds|rps|qps|k|m)?\s*"
    r"(?:requests/sec|concurrent users|latency|throughput|uptime|x faster|%|percent)|"
    r"benchmarks show|codebase achieves|verified benchmark)\b",
    re.IGNORECASE,
)
_BACKTICK_TOKEN_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_]*)`")
_TECH_ENTITY_TERMS: tuple[str, ...] = (
    "redis",
    "memcached",
    "mongodb",
    "postgres",
    "postgresql",
    "mysql",
    "kafka",
    "rabbitmq",
    "celery",
    "elasticsearch",
    "pinecone",
    "qdrant",
    "weaviate",
    "milvus",
    "jwt",
    "oauth",
    "graphql",
    "grpc",
    "kubernetes",
    "dynamodb",
    "cassandra",
    "stripe",
)
_COMMON_NON_SYMBOL_BACKTICKS: frozenset[str] = frozenset(
    {
        "none",
        "true",
        "false",
        "null",
        "self",
        "cls",
        "http",
        "https",
        "json",
        "yaml",
        "toml",
        "rest",
        "crud",
        "acid",
        "async",
        "await",
        "post",
        "get",
        "put",
        "patch",
        "delete",
        "sqlite",
        "sqlite3",
        "fastapi",
        "chromadb",
        "langgraph",
        "pydantic",
        "python",
        "react",
        "vite",
        "typescript",
    }
)


def _normalize_question_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text.lower())).strip()


def _extract_structural_skeleton(text: str) -> str:
    """Strip cited paths, backticked symbols, and quotes to detect boilerplate clones."""
    stripped = _FILE_PATH_RE.sub(" ", text)
    stripped = re.sub(r"`[^`]+`", " ", stripped)
    stripped = re.sub(r"'[^']+'", " ", stripped)
    stripped = re.sub(r"\"[^\"]+\"", " ", stripped)
    return _normalize_question_text(stripped)


def _shared_clause_run(text_a: str, text_b: str, min_words: int = 6) -> bool:
    """Return True if two structural skeletons share any contiguous >=6-word clause."""
    words_a = text_a.split()
    words_b = text_b.split()
    if len(words_a) < min_words or len(words_b) < min_words:
        return False
    shingles_a = {
        " ".join(words_a[i : i + min_words])
        for i in range(len(words_a) - min_words + 1)
    }
    for j in range(len(words_b) - min_words + 1):
        if " ".join(words_b[j : j + min_words]) in shingles_a:
            return True
    return False


def _is_hypothetical_question(text: str) -> bool:
    return bool(_HYPOTHETICAL_FRAMING_RE.search(text))


def _is_neutral_existence_question(text: str) -> bool:
    return bool(_NEUTRAL_EXISTENCE_RE.search(text))


def _attributes_to_candidate(text: str) -> bool:
    return bool(_CANDIDATE_ATTRIBUTION_RE.search(text))


def _extract_meaningful_terms(text: str) -> set[str]:
    stopwords = {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "how",
        "what",
        "why",
        "does",
        "are",
        "was",
        "were",
        "your",
        "you",
        "can",
        "could",
        "would",
        "about",
        "explain",
        "describe",
        "walk",
        "tell",
        "have",
        "has",
        "had",
        "not",
        "but",
        "engineering",
        "software",
        "project",
        "system",
        "code",
        "design",
        "outside",
    }
    return {t for t in re.findall(r"[a-z0-9_]{3,}", text.lower()) if t not in stopwords}


def build_generation_context(
    state: Mapping[str, Any],
    max_turns_history: int = 3,
    max_evidence_items: int = 4,
) -> tuple[QuestionGenerationContext, InterviewBlueprint | None]:
    """Assemble a selective, size-bounded QuestionGenerationContext from InterviewState."""
    repo_id = str(state.get("repo_id") or "unknown/repo")
    current_turn = int(state.get("current_turn", 0))
    max_turns = int(state.get("max_turns", 5))
    follow_up_count = int(state.get("follow_up_count", 0))
    max_follow_ups = int(state.get("max_follow_ups", 2))
    interview_type = str(state.get("interview_type") or "system_design")
    difficulty = str(state.get("difficulty") or "medium")

    blueprint: InterviewBlueprint | None = None
    raw_bp = state.get("blueprint")
    if isinstance(raw_bp, dict) and raw_bp:
        try:
            blueprint = InterviewBlueprint.model_validate(raw_bp)
        except Exception:
            blueprint = None

    memory: ConversationMemoryController | None = None
    raw_mem = state.get("memory")
    if isinstance(raw_mem, dict) and raw_mem:
        try:
            memory = ConversationMemoryController.from_dict(raw_mem)
        except Exception:
            memory = None

    plan_dict = state.get("current_plan") if isinstance(state.get("current_plan"), dict) else {}
    plan_dict = plan_dict or {}

    # Stage & Angle resolution
    stage = InterviewStage.PROJECT_UNDERSTANDING
    raw_stage = plan_dict.get("stage") or state.get("interview_stage")
    if raw_stage:
        try:
            stage = InterviewStage(str(raw_stage))
        except ValueError:
            stage = InterviewStage.PROJECT_UNDERSTANDING

    angle = InvestigationAngle.PURPOSE_AND_VALUE
    if plan_dict.get("angle"):
        try:
            angle = InvestigationAngle(str(plan_dict["angle"]))
        except ValueError:
            angle = InvestigationAngle.ARCHITECTURE_OVERVIEW
    elif follow_up_count > 0:
        angle = InvestigationAngle.GAP_CLARIFICATION

    concept_id = str(plan_dict.get("concept_id") or f"turn_{current_turn}_topic")
    concept: BlueprintConcept | None = (
        blueprint.get_concept(concept_id) if blueprint is not None else None
    )

    concept_name = str(
        plan_dict.get("concept_name")
        or (concept.name if concept else None)
        or state.get("current_topic")
        or "System Architecture"
    )
    concept_description = concept.description if concept else ""
    objective = str(
        plan_dict.get("objective")
        or f"Investigate '{concept_name}' from the '{angle.label}' perspective."
    )
    target_modules = list(
        plan_dict.get("target_modules")
        or (concept.relevant_modules if concept else [])
        or []
    )
    evidence_refs = list(
        plan_dict.get("evidence_references")
        or (concept.evidence_references if concept else [])
        or []
    )
    expected_understanding = list(concept.expected_understanding) if concept else []
    revisit_reason = (
        str(plan_dict["revisit_reason"]) if plan_dict.get("revisit_reason") else None
    )
    is_follow_up = bool(plan_dict.get("is_follow_up") or follow_up_count > 0)
    version_drift_detected = bool(plan_dict.get("version_drift_detected", False))

    # Selective repository knowledge
    project_name = blueprint.project_name if blueprint else repo_id
    purpose = blueprint.purpose if blueprint else ""
    problem_statement = blueprint.problem_statement if blueprint else ""
    system_architecture = ""
    relevant_modules: list[str] = list(target_modules)
    relevant_data_flows: list[str] = []
    relevant_decisions: list[str] = []
    verified_facts: list[str] = []
    reasonable_inferences: list[str] = []
    known_limitations: list[str] = []
    unknown_areas: list[str] = []
    known_file_paths: set[str] = set(target_modules)

    if blueprint is not None:
        if blueprint.concepts:
            for c in blueprint.concepts:
                known_file_paths.update(c.relevant_modules)
                if c.stage == InterviewStage.SYSTEM_ARCHITECTURE and not system_architecture:
                    system_architecture = c.description
                if c.stage == InterviewStage.SYSTEM_ARCHITECTURE and (
                    "flow" in c.concept_id or "flow" in c.name.lower()
                ):
                    if (
                        not target_modules
                        or any(m in c.relevant_modules for m in target_modules)
                        or c.concept_id == concept_id
                    ):
                        relevant_data_flows.append(f"{c.name}: {c.description}")
                if c.stage == InterviewStage.ENGINEERING_DECISIONS:
                    if (
                        not target_modules
                        or any(m in c.relevant_modules for m in target_modules)
                        or c.concept_id == concept_id
                    ):
                        relevant_decisions.append(f"{c.name}: {c.description}")
                if len(relevant_modules) < 4:
                    for m in c.relevant_modules:
                        if m not in relevant_modules:
                            relevant_modules.append(m)

        # Match relevant verified facts by module/concept terms
        filter_terms = _extract_meaningful_terms(
            f"{concept_name} {' '.join(target_modules)}"
        )
        matched_facts = [
            f
            for f in blueprint.verified_facts
            if any(term in f.lower() for term in filter_terms)
        ]
        verified_facts = (matched_facts or list(blueprint.verified_facts))[:5]
        reasonable_inferences = list(blueprint.reasonable_inferences[:3])
        known_limitations = list(blueprint.known_limitations[:3])
        unknown_areas = list(blueprint.unknown_areas[:3])

    # Bounded evidence items from state['current_context']
    raw_chunks = list(state.get("current_context") or [])
    for ch in raw_chunks:
        fp = str(ch.get("file_path") or "").strip()
        if fp:
            known_file_paths.add(fp)

    # Prioritize chunks matching target_modules
    target_set = {m.lower() for m in target_modules}
    prioritized_chunks = sorted(
        raw_chunks,
        key=lambda c: (
            0 if str(c.get("file_path") or "").lower() in target_set else 1,
            -float(c.get("score", 0.0)),
        ),
    )[:max_evidence_items]

    evidence_items: list[BoundedEvidenceItem] = []
    for idx, c in enumerate(prioritized_chunks, start=1):
        evidence_items.append(
            BoundedEvidenceItem(
                evidence_id=f"ev_{idx}",
                file_path=str(c.get("file_path") or "unknown"),
                start_line=c.get("start_line"),
                end_line=c.get("end_line"),
                symbol_name=c.get("symbol_name"),
                language=str(c.get("language") or "text"),
                snippet=str(c.get("content") or "")[:1200],
                score=float(c.get("score", 0.0)),
            )
        )

    # Bounded conversation memory
    recent_turns: list[BoundedTurnSummary] = []
    previous_questions: list[str] = []
    previous_objectives: list[str] = []
    concept_status = ConceptStatus.NOT_EXPLORED
    understanding_status = UnderstandingStatus.UNTESTED
    conceptual_understanding = False
    repo_grounded = False
    relevant_claims: list[BoundedClaimItem] = []
    unsupported_claims: list[BoundedClaimItem] = []
    contradictions: list[BoundedClaimItem] = []
    unresolved_explanations: list[str] = []
    open_follow_ups: list[str] = []
    angles_explored: list[str] = []

    if memory is not None:
        previous_questions = list(memory.state.asked_questions[-25:])
        previous_objectives = list(memory.state.previous_objectives[-5:])
        rec = memory.coverage.get_record(concept_id)
        if rec is not None:
            concept_status = rec.status
            understanding_status = rec.understanding_status
            conceptual_understanding = rec.conceptual_understanding
            repo_grounded = rec.repo_grounded
            angles_explored = list(rec.angles_explored)

        # Select recent turns + any turn matching concept_id
        matching_turns = [
            t for t in memory.state.turns if t.concept_id == concept_id
        ]
        tail_turns = list(memory.state.turns[-max_turns_history:])
        seen_turn_keys: set[tuple[int, bool]] = set()
        selected_turns = []
        for t in [*matching_turns[-2:], *tail_turns]:
            key = (t.turn_index, t.is_follow_up)
            if key not in seen_turn_keys:
                seen_turn_keys.add(key)
                selected_turns.append(t)
        selected_turns.sort(key=lambda t: (t.turn_index, int(t.is_follow_up)))
        selected_turns = selected_turns[-(max_turns_history + 1) :]

        for t in selected_turns:
            recent_turns.append(
                BoundedTurnSummary(
                    turn_index=t.turn_index,
                    stage=t.stage.value,
                    concept_id=t.concept_id,
                    topic=t.topic,
                    question=t.question,
                    candidate_answer=t.candidate_answer,
                    score=t.score,
                    is_follow_up=t.is_follow_up,
                )
            )

        # Claims, unsupported claims, contradictions scoped to relevant concept or latest turn
        latest_t_idx = memory.state.turns[-1].turn_index if memory.state.turns else -1
        for cl in memory.state.claims:
            if cl.concept_id == concept_id or cl.turn_index == latest_t_idx:
                relevant_claims.append(
                    BoundedClaimItem(
                        turn_index=cl.turn_index,
                        concept_id=cl.concept_id,
                        statement=cl.statement,
                        verdict=cl.verdict,
                        contradiction_detail=cl.contradiction_detail,
                    )
                )
        for uc in memory.state.unsupported_claims:
            if not uc.resolved and (
                uc.concept_id == concept_id or uc.turn_index == latest_t_idx or is_follow_up
            ):
                unsupported_claims.append(
                    BoundedClaimItem(
                        turn_index=uc.turn_index,
                        concept_id=uc.concept_id,
                        statement=uc.statement,
                        verdict=uc.verdict,
                    )
                )
        for cr in memory.state.contradictions:
            if not cr.resolved and (
                cr.concept_id == concept_id or cr.turn_index == latest_t_idx or is_follow_up
            ):
                contradictions.append(
                    BoundedClaimItem(
                        turn_index=cr.turn_index,
                        concept_id=cr.concept_id,
                        statement=cr.statement,
                        verdict=cr.verdict,
                        contradiction_detail=cr.contradiction_detail,
                    )
                )
        unresolved_explanations = list(memory.state.unresolved_explanations[-3:])
        open_follow_ups = [
            opp.reason
            for opp in memory.get_open_follow_ups()
            if opp.concept_id == concept_id or is_follow_up
        ][:2]
    else:
        # Legacy state compatibility when memory is absent
        raw_turns = list(state.get("turns") or [])
        for t_raw in raw_turns[-max_turns_history:]:
            if isinstance(t_raw, dict):
                q_str = str(t_raw.get("question") or "")
                if q_str:
                    previous_questions.append(q_str)
                recent_turns.append(
                    BoundedTurnSummary(
                        turn_index=int(t_raw.get("turn_index", 0)),
                        stage=stage.value,
                        concept_id=concept_id,
                        topic=str(t_raw.get("topic") or concept_name),
                        question=q_str,
                        candidate_answer=str(t_raw.get("candidate_answer") or ""),
                        is_follow_up=bool(t_raw.get("is_follow_up", False)),
                    )
                )

    ctx = QuestionGenerationContext(
        repo_id=repo_id,
        project_name=project_name,
        purpose=purpose,
        problem_statement=problem_statement,
        system_architecture=system_architecture,
        relevant_modules=relevant_modules[:5],
        relevant_data_flows=relevant_data_flows[:2],
        relevant_decisions=relevant_decisions[:2],
        verified_facts=verified_facts,
        reasonable_inferences=reasonable_inferences,
        known_limitations=known_limitations,
        unknown_areas=unknown_areas,
        known_file_paths=sorted(known_file_paths),
        stage=stage,
        stage_title=stage.display_title,
        concept_id=concept_id,
        concept_name=concept_name,
        concept_description=concept_description,
        objective=objective,
        angle=angle,
        angle_label=angle.label,
        target_modules=target_modules,
        evidence_references=evidence_refs[:5],
        expected_understanding=expected_understanding,
        revisit_reason=revisit_reason,
        is_follow_up=is_follow_up,
        dependencies=list(concept.dependencies) if concept else [],
        version_drift_detected=version_drift_detected,
        recent_turns=recent_turns,
        previous_questions=previous_questions,
        previous_objectives=previous_objectives,
        concept_status=concept_status,
        understanding_status=understanding_status,
        conceptual_understanding=conceptual_understanding,
        repo_grounded=repo_grounded,
        relevant_claims=relevant_claims[:4],
        unsupported_claims=unsupported_claims[:3],
        contradictions=contradictions[:3],
        unresolved_explanations=unresolved_explanations,
        open_follow_ups=open_follow_ups,
        angles_already_explored=angles_explored,
        evidence_items=evidence_items,
        interview_type=interview_type,
        difficulty=difficulty,
        current_turn=current_turn,
        max_turns=max_turns,
        remaining_turns=max(0, max_turns - current_turn),
        follow_up_count=follow_up_count,
        max_follow_ups=max_follow_ups,
    )
    return ctx, blueprint


def _is_known_file_citation(cited: str, known_paths: set[str]) -> bool:
    """Return True if a cited file path matches any known repository file path or basename."""
    normalized = cited.strip().replace("\\", "/").lstrip("./").lower()
    if not normalized:
        return True
    known_lower = {p.replace("\\", "/").lstrip("./").lower() for p in known_paths if p}
    if normalized in known_lower:
        return True
    cited_base = normalized.rsplit("/", 1)[-1]
    known_bases = {p.rsplit("/", 1)[-1] for p in known_lower}
    return "/" not in normalized and cited_base in known_bases


def validate_generated_question(
    payload: GeneratedQuestionPayload,
    ctx: QuestionGenerationContext,
    blueprint: InterviewBlueprint | None = None,
) -> QuestionValidationResult:
    """Deterministically validate LLM-generated question payload against plan and memory."""
    reasons: list[str] = []
    q_text = payload.question_text.strip()
    q_lower = q_text.lower()

    if len(q_text) < 10:
        reasons.append("Generated question_text is too short or empty.")

    # 1. Concept ID & investigation angle lock
    if payload.concept_id != ctx.concept_id:
        reasons.append(
            f"concept_id mismatch: expected '{ctx.concept_id}', got '{payload.concept_id}'."
        )

    valid_angles = {a.value for a in InvestigationAngle}
    if payload.investigation_angle not in valid_angles:
        reasons.append(f"Invalid investigation_angle '{payload.investigation_angle}'.")
    elif payload.investigation_angle != ctx.angle.value:
        compatible_follow_up_angles = {
            InvestigationAngle.GAP_CLARIFICATION.value,
            InvestigationAngle.CONTRADICTION_RESOLUTION.value,
            InvestigationAngle.SECURITY_AND_BOUNDARIES.value,
            InvestigationAngle.ERROR_HANDLING.value,
            InvestigationAngle.CONCURRENCY_AND_STATE.value,
            InvestigationAngle.EDGE_CASES.value,
        }
        if not (ctx.is_follow_up and payload.investigation_angle in compatible_follow_up_angles):
            reasons.append(
                f"Incompatible investigation_angle '{payload.investigation_angle}' "
                f"for planned angle '{ctx.angle.value}'."
            )

    # 2. Evidence ID & turn ID reference integrity
    valid_ev_ids = {item.evidence_id for item in ctx.evidence_items}
    unknown_evs = [eid for eid in payload.evidence_ids_used if eid not in valid_ev_ids]
    if unknown_evs:
        reasons.append(f"Referenced non-existent evidence_ids_used: {unknown_evs}.")

    valid_turn_ids = {t.turn_index for t in ctx.recent_turns}
    unknown_turns = [tid for tid in payload.referenced_turn_ids if tid not in valid_turn_ids]
    if unknown_turns:
        reasons.append(f"Referenced non-existent turn IDs: {unknown_turns}.")

    # 3. Prompt-injection & internal metadata leak check
    for bad_marker in _LEAKED_INTERNAL_TERMS:
        if bad_marker in q_lower:
            reasons.append(f"Question leaked restricted internal/injection term '{bad_marker}'.")

    repo_domain_text = f"{ctx.project_name} {ctx.purpose} {' '.join(ctx.known_file_paths)}".lower()
    for fw_term in _INTERNAL_FRAMEWORK_MENTIONS:
        if fw_term in q_lower and fw_term not in repo_domain_text:
            reasons.append(f"Question exposed internal orchestration term '{fw_term}'.")

    known_paths = set(ctx.known_file_paths) | {item.file_path for item in ctx.evidence_items}
    known_path_lowers = {p.replace("\\", "/").lstrip("./").lower() for p in known_paths if p}
    known_symbols: set[str] = {
        item.symbol_name.lower() for item in ctx.evidence_items if item.symbol_name
    }
    evidence_and_fact_blob = " ".join(
        [
            ctx.project_name,
            ctx.purpose,
            ctx.problem_statement,
            ctx.system_architecture,
            ctx.concept_name,
            ctx.concept_description,
            ctx.objective,
            *ctx.verified_facts,
            *ctx.reasonable_inferences,
            *ctx.known_limitations,
            *ctx.relevant_modules,
            *ctx.target_modules,
            *ctx.relevant_decisions,
            *ctx.relevant_data_flows,
            *(item.file_path for item in ctx.evidence_items),
            *(item.symbol_name or "" for item in ctx.evidence_items),
            *(item.snippet for item in ctx.evidence_items),
            *known_paths,
        ]
    )
    known_ident_tokens = {
        tok.lower() for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", evidence_and_fact_blob)
    }

    # Reject leaked stage/concept/angle/evidence/numbering identifiers while preserving real symbols
    if _INTERNAL_STAGE_RE.search(q_text):
        reasons.append("Question leaked an internal stage identifier.")
    if _INTERNAL_NUMBERING_RE.search(q_text):
        reasons.append("Question exposed artificial follow-up numbering or canned wrapper.")
    for match in _INTERNAL_CONCEPT_PREFIX_RE.finditer(q_text):
        leaked_cid = match.group(0)
        if (
            leaked_cid.lower() not in known_symbols
            and leaked_cid.lower() not in known_path_lowers
        ):
            reasons.append(f"Question leaked internal concept identifier '{leaked_cid}'.")
            break
    all_concept_ids = {ctx.concept_id} | (
        {c.concept_id for c in blueprint.concepts} if blueprint is not None else set()
    )
    for cid_item in all_concept_ids:
        if (
            cid_item
            and len(cid_item) >= 4
            and cid_item.lower() in q_lower
            and cid_item.lower() not in known_symbols
            and cid_item.lower() not in known_path_lowers
        ):
            reasons.append(f"Question leaked internal concept identifier '{cid_item}'.")
            break
    for match in _INTERNAL_EVIDENCE_ID_RE.finditer(q_text):
        ev_tok = match.group(0)
        if ev_tok.lower() not in known_symbols:
            reasons.append(f"Question leaked internal evidence identifier '{ev_tok}'.")
            break

    q_ident_tokens = {tok.lower() for tok in re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", q_text)}
    leaked_enum_angles = (q_ident_tokens & _INVESTIGATION_ANGLE_TOKENS) - known_symbols
    if leaked_enum_angles:
        reasons.append(
            "Question leaked internal investigation enum label "
            f"'{sorted(leaked_enum_angles)[0]}'."
        )
    leaked_fields = (q_ident_tokens & _INTERNAL_FIELD_TOKENS) - known_symbols
    if leaked_fields:
        reasons.append(
            f"Question leaked internal orchestration field '{sorted(leaked_fields)[0]}'."
        )

    # 4. Invented file/module path check & evidence consistency
    cited_files: list[str] = []
    for match in _FILE_PATH_RE.finditer(q_text):
        cited = match.group(1) or match.group(2) or ""
        if cited:
            cited_files.append(cited)
            if known_paths and not _is_known_file_citation(cited, known_paths):
                reasons.append(f"Question cites unknown/unverified file path '{cited}'.")

    # Reject invented backticked code symbols when repository symbols/snippets are known
    is_hypothetical = _is_hypothetical_question(q_text)
    is_neutral = _is_neutral_existence_question(q_text)
    attributes_candidate = _attributes_to_candidate(q_text)
    candidate_claim_blob = " ".join(
        [
            *(t.candidate_answer for t in ctx.recent_turns),
            *(c.statement for c in ctx.contradictions),
            *(u.statement for u in ctx.unsupported_claims),
        ]
    ).lower()

    if not is_hypothetical and (known_symbols or ctx.evidence_items):
        for sym_match in _BACKTICK_TOKEN_RE.finditer(q_text):
            sym_tok = sym_match.group(1)
            sym_low = sym_tok.lower()
            if sym_low in _COMMON_NON_SYMBOL_BACKTICKS:
                continue
            if sym_low in known_ident_tokens:
                continue
            if sym_low in known_path_lowers or any(
                p.rsplit("/", 1)[-1].split(".")[0] == sym_low for p in known_path_lowers
            ):
                continue
            if attributes_candidate and sym_low in candidate_claim_blob:
                continue
            # Check CamelCase or snake_case symbol shape
            if "_" in sym_tok or (
                any(c.isupper() for c in sym_tok[1:]) and len(sym_tok) >= 4
            ):
                reasons.append(
                    f"Question references unverified symbol '{sym_tok}' "
                    "not found in repository evidence."
                )
                break

    # Reject unverified tech assertions unless hypothetical, neutral, or attributed to candidate
    if not is_hypothetical and not is_neutral:
        repo_tech_lower = evidence_and_fact_blob.lower()
        for tech in _TECH_ENTITY_TERMS:
            if re.search(rf"\b{re.escape(tech)}\b", q_lower):
                alias_match = (
                    tech in repo_tech_lower
                    or (tech == "postgres" and "postgresql" in repo_tech_lower)
                    or (tech == "postgresql" and "postgres" in repo_tech_lower)
                )
                if alias_match:
                    continue
                if attributes_candidate and tech in candidate_claim_blob:
                    continue
                reasons.append(
                    f"Question asserts unverified technology '{tech}' "
                    "not supported by repository evidence."
                )
                break

    # Reject candidate-claimed or invented benchmarks presented as verified repository facts
    if _BENCHMARK_ASSERTION_RE.search(q_text) and not is_hypothetical and not attributes_candidate:
        bench_matches = _BENCHMARK_ASSERTION_RE.findall(q_text)
        repo_facts_lower = " ".join(
            [*ctx.verified_facts, *(item.snippet for item in ctx.evidence_items)]
        ).lower()
        for bm in bench_matches:
            if str(bm).strip().lower() not in repo_facts_lower:
                reasons.append(
                    "Question presents an unverified benchmark metric as a repository fact."
                )
                break

    # Validate attached evidence_ids_used against explicitly cited files
    if payload.evidence_ids_used and cited_files:
        ev_map = {item.evidence_id: item for item in ctx.evidence_items}
        selected_evs = [ev_map[eid] for eid in payload.evidence_ids_used if eid in ev_map]
        if selected_evs:
            selected_paths = {item.file_path for item in selected_evs if item.file_path}
            path_matched = any(
                _is_known_file_citation(cf, selected_paths) for cf in cited_files
            )
            selected_blob = " ".join(
                f"{item.symbol_name or ''} {item.snippet[:400]}" for item in selected_evs
            )
            q_terms_check = (
                _extract_meaningful_terms(q_text) & _extract_meaningful_terms(selected_blob)
            )
            if not path_matched and not q_terms_check:
                reasons.append(
                    "Attached evidence_ids_used do not correspond to the module or claim "
                    "in question_text."
                )

    # 5. Semantic alignment against blueprint (do not trust concept_id alone)
    if blueprint is not None and not blueprint.is_sparse_fallback:
        actual_cid, alignment = resolve_question_concept_alignment(
            blueprint=blueprint,
            planned_concept_id=ctx.concept_id,
            question_text=q_text,
            topic=ctx.concept_name,
        )
        if alignment == "diverged":
            reasons.append(
                f"Question text diverged to unrelated concept '{actual_cid}' "
                f"instead of '{ctx.concept_id}'."
            )

    # 6. Relevance check: ensure question connects to the active objective/concept/context
    q_terms = _extract_meaningful_terms(q_text)
    anchor_blob = " ".join(
        [
            ctx.project_name,
            ctx.repo_id,
            ctx.purpose,
            ctx.concept_name,
            ctx.concept_description,
            ctx.objective,
            *ctx.target_modules,
            *ctx.relevant_modules,
            *(item.symbol_name or "" for item in ctx.evidence_items),
            *(c.statement for c in ctx.contradictions),
            *(u.statement for u in ctx.unsupported_claims),
            *(t.candidate_answer for t in ctx.recent_turns[-1:]),
        ]
    )
    anchor_terms = _extract_meaningful_terms(anchor_blob)
    if anchor_terms and not (q_terms & anchor_terms):
        reasons.append("Question appears off-topic relative to the active concept and objective.")

    # 6b. Follow-up anchoring check: reject unrelated follow-ups ignoring the active gap
    if ctx.is_follow_up and (
        ctx.contradictions or ctx.unsupported_claims or ctx.open_follow_ups or ctx.revisit_reason
    ):
        fu_parts: list[str] = [
            *(f"{c.statement} {c.contradiction_detail or ''}" for c in ctx.contradictions),
            *(u.statement for u in ctx.unsupported_claims),
            *ctx.open_follow_ups,
        ]
        if ctx.revisit_reason:
            fu_parts.append(ctx.revisit_reason)
        if ctx.recent_turns:
            fu_parts.append(ctx.recent_turns[-1].candidate_answer)
        fu_generic = {
            "component",
            "components",
            "contract",
            "contracts",
            "validate",
            "validates",
            "following",
            "address",
            "clarify",
            "verify",
            "resolve",
            "discrepancy",
            "contradicted",
            "contradiction",
            "unsupported",
            "claim",
            "earlier",
            "previous",
            "candidate",
            "repository",
            "codebase",
            "behavior",
        }
        fu_generic.update(_extract_meaningful_terms(ctx.project_name))
        fu_anchor_terms = _extract_meaningful_terms(" ".join(fu_parts)) - fu_generic
        if len(fu_anchor_terms) >= 2 and not (q_terms & fu_anchor_terms):
            reasons.append(
                "Follow-up question does not address the recorded discrepancy, claim, or gap."
            )

    # 7. Anti-repetition / duplicate & boilerplate template check against previous questions
    norm_q = _normalize_question_text(q_text)
    skel_q = _extract_structural_skeleton(q_text)
    for prev_q in ctx.previous_questions:
        if not prev_q.strip():
            continue
        if norm_q == _normalize_question_text(prev_q):
            reasons.append("Question is an exact duplicate of a previously asked question.")
            break
        sim = compute_objective_similarity(q_text, prev_q)
        if sim >= 0.65:
            reasons.append(
                f"Question is semantically redundant with an earlier question (sim={sim:.2f})."
            )
            break
        skel_prev = _extract_structural_skeleton(prev_q)
        if skel_q and skel_prev:
            skel_terms_q = _extract_meaningful_terms(skel_q)
            skel_terms_p = _extract_meaningful_terms(skel_prev)
            if (
                len(skel_terms_q) >= 4
                and len(skel_terms_p) >= 4
                and (
                    skel_q == skel_prev
                    or compute_objective_similarity(skel_q, skel_prev) >= 0.65
                )
            ) or _shared_clause_run(skel_q, skel_prev, min_words=6):
                reasons.append(
                    "Question repeats a previously used sentence structure "
                    "with superficial substitution."
                )
                break

    return QuestionValidationResult(is_valid=len(reasons) == 0, reasons=reasons)


def build_aligned_fallback_question(ctx: QuestionGenerationContext) -> GeneratedQuestionPayload:
    """Construct a deterministic, plan-aligned fallback question when Gemini cannot be used."""
    used_ev_ids = (
        [item.evidence_id for item in ctx.evidence_items[:1]]
        if not ctx.version_drift_detected
        else []
    )
    ref_turns: list[int] = []
    follow_up_type: FollowUpType = "none"

    candidates: list[str] = []
    if ctx.is_follow_up and ctx.contradictions:
        c = ctx.contradictions[0]
        ref_turns = (
            [c.turn_index]
            if any(t.turn_index == c.turn_index for t in ctx.recent_turns)
            else []
        )
        follow_up_type = "contradiction"
        short_stmt = c.statement.strip()
        if len(short_stmt) > 95:
            short_stmt = f"{short_stmt[:92].rstrip()}..."
        detail = c.contradiction_detail or "what the available source files show"
        if len(detail) > 120:
            detail = f"{detail[:117].rstrip()}..."
        candidates.append(
            f"Earlier you noted \"{short_stmt}\", whereas the codebase reflects "
            f"{detail}. How do those reconcile in '{ctx.project_name}'?"
        )
        candidates.append(
            f"Can you clarify the difference between your earlier statement and {detail} "
            f"around {ctx.concept_name}?"
        )
        candidates.append(
            f"On '{ctx.concept_name}', which implementation detail explains {detail} "
            "despite what you mentioned earlier?"
        )
    elif ctx.is_follow_up and ctx.unsupported_claims:
        u = ctx.unsupported_claims[0]
        ref_turns = (
            [u.turn_index]
            if any(t.turn_index == u.turn_index for t in ctx.recent_turns)
            else []
        )
        follow_up_type = "unsupported_claim"
        short_u = u.statement.strip()
        if len(short_u) > 95:
            short_u = f"{short_u[:92].rstrip()}..."
        candidates.append(
            f"You mentioned \"{short_u}\"—what concrete mechanism or check in "
            f"'{ctx.concept_name}' backs that up?"
        )
        candidates.append(
            f"How was your claim on '{ctx.concept_name}' verified in practice or tested in code?"
        )
        candidates.append(
            f"What implementation evidence in '{ctx.project_name}' supports those numbers or "
            "guarantees?"
        )
    elif ctx.is_follow_up and ctx.open_follow_ups:
        follow_up_type = "clarification"
        gap_txt = ctx.open_follow_ups[0].strip()
        if len(gap_txt) > 110:
            gap_txt = f"{gap_txt[:107].rstrip()}..."
        candidates.append(
            f"On '{ctx.concept_name}', could you clarify how the implementation handles {gap_txt}?"
        )
        candidates.append(
            f"Could you expand briefly on '{ctx.concept_name}', specifically around "
            f"{ctx.angle.label.lower()}?"
        )
        candidates.append(
            f"Walking through '{ctx.concept_name}' step by step, what key detail closes that gap?"
        )
    elif ctx.stage == InterviewStage.PROJECT_UNDERSTANDING:
        candidates.append(
            f"What core problem does '{ctx.project_name}' solve, who relies on it, "
            "and why did you build it this way?"
        )
        candidates.append(
            f"Beyond basic setup, which capability in '{ctx.project_name}' "
            "delivers the main value for users?"
        )
    elif ctx.stage == InterviewStage.SYSTEM_ARCHITECTURE:
        mods = ", ".join(f"`{m}`" for m in ctx.target_modules[:2])
        if mods and not ctx.version_drift_detected:
            candidates.append(
                f"How do {mods} exchange data and divide responsibilities "
                f"for '{ctx.concept_name}'?"
            )
            candidates.append(
                f"Tracing a request through {mods}, where do the key boundaries "
                f"sit for '{ctx.concept_name}'?"
            )
        else:
            candidates.append(
                f"How is '{ctx.concept_name}' structured relative to the rest "
                f"of '{ctx.project_name}'?"
            )
    elif ctx.stage == InterviewStage.ENGINEERING_DECISIONS:
        candidates.append(
            f"Regarding '{ctx.concept_name}' in '{ctx.project_name}', what key "
            "trade-offs shaped the choice over alternatives?"
        )
        candidates.append(
            f"What constraints or failure risks drove your decisions around "
            f"'{ctx.concept_name}'?"
        )
    elif ctx.stage == InterviewStage.IMPLEMENTATION_INVESTIGATION:
        if ctx.evidence_items and not ctx.version_drift_detected:
            ev = ctx.evidence_items[0]
            target_sym = (
                f"`{ev.symbol_name}` in `{ev.file_path}`"
                if ev.symbol_name
                else f"`{ev.file_path}`"
            )
            candidates.append(
                f"Looking closely at {target_sym}, how does '{ctx.concept_name}' "
                f"handle {ctx.angle.label.lower()}?"
            )
            candidates.append(
                f"What key edge cases or state transitions must {target_sym} account for?"
            )
        elif ctx.target_modules and not ctx.version_drift_detected:
            candidates.append(
                f"In `{ctx.target_modules[0]}`, how is '{ctx.concept_name}' "
                f"implemented around {ctx.angle.label.lower()}?"
            )
        else:
            candidates.append(
                "At the code level, what constraints or edge cases matter most "
                f"for '{ctx.concept_name}'?"
            )
    else:
        candidates.append(
            f"Revisiting '{ctx.concept_name}' in '{ctx.project_name}', what aspects "
            f"of {ctx.angle.label.lower()} still need clarification?"
        )

    # Pick first candidate that avoids exact and structural repetition
    q_text = candidates[0]
    for cand in candidates:
        norm_cand = _normalize_question_text(cand)
        skel_cand = _extract_structural_skeleton(cand)
        repeats = any(
            norm_cand == _normalize_question_text(pq)
            or compute_objective_similarity(cand, pq) >= 0.72
            or _shared_clause_run(skel_cand, _extract_structural_skeleton(pq), min_words=6)
            for pq in ctx.previous_questions
            if pq.strip()
        )
        if not repeats:
            q_text = cand
            break
    else:
        # Clean natural alternative without leaking raw objective wrappers or turn numbers
        variants = (
            f"Looking specifically at {ctx.angle.label.lower()} within '{ctx.concept_name}', "
            "what concrete edge conditions or constraints matter most in practice?",
            f"Zooming in on '{ctx.concept_name}', how does '{ctx.project_name}' handle "
            f"{ctx.angle.label.lower()} when inputs or state deviate from the happy path?",
            f"Stepping back on '{ctx.concept_name}', what key assumptions underlie "
            f"{ctx.angle.label.lower()} in this part of '{ctx.project_name}'?",
        )
        turn_hint = ctx.current_turn + ctx.follow_up_count + len(ctx.previous_questions)
        q_text = variants[turn_hint % len(variants)]

    return GeneratedQuestionPayload(
        question_text=q_text,
        concept_id=ctx.concept_id,
        investigation_angle=ctx.angle.value,
        question_intent=(
            f"Aligned fallback inquiry for {ctx.concept_name} ({ctx.angle.value})."[:300]
        ),
        evidence_ids_used=used_ev_ids,
        referenced_turn_ids=ref_turns,
        follow_up_type=follow_up_type,
    )


def build_aligned_rubric(
    ctx: QuestionGenerationContext,
    payload: GeneratedQuestionPayload,
) -> tuple[EvaluationRubric, list[ContextChunkRef]]:
    """Build an EvaluationRubric and ContextChunkRef list strictly aligned with the question."""
    ev_map = {item.evidence_id: item for item in ctx.evidence_items}
    selected_items = [ev_map[eid] for eid in payload.evidence_ids_used if eid in ev_map]
    if not selected_items and ctx.evidence_items and not ctx.version_drift_detected:
        if ctx.stage == InterviewStage.PROJECT_UNDERSTANDING:
            doc_items = [
                item
                for item in ctx.evidence_items
                if item.file_path.lower().endswith((".md", ".txt", ".rst"))
            ]
            selected_items = (doc_items or ctx.evidence_items)[:2]
        else:
            selected_items = ctx.evidence_items[:2]

    code_refs = [
        ContextChunkRef(
            file_path=item.file_path,
            start_line=item.start_line,
            end_line=item.end_line,
            symbol_name=item.symbol_name,
            content=item.snippet,
            language=item.language,
            score=item.score,
        )
        for item in selected_items
    ]

    criteria: list[str] = list(ctx.expected_understanding[:3])
    if not criteria:
        criteria = [
            f"Accurate technical explanation of {ctx.concept_name}",
            f"Analysis of {ctx.angle.label.lower()}",
        ]
    if payload.follow_up_type == "contradiction" and ctx.contradictions:
        criteria.insert(0, "Clear reconciliation of prior statement against repository behavior")
    elif payload.follow_up_type == "unsupported_claim":
        criteria.insert(0, "Concrete implementation evidence or verification supporting claim")

    applicable_dims, dim_weights = infer_question_dimension_policy(
        payload.question_text,
        stage=ctx.stage.value,
        investigation_angle=payload.investigation_angle or ctx.angle.value,
        follow_up_type=payload.follow_up_type,
    )

    key_points: list[str] = []
    if ctx.stage == InterviewStage.PROJECT_UNDERSTANDING and payload.follow_up_type == "none":
        # Concept-focused key points for Stage 1 rather than forcing code module file names
        for concept_pt in [*ctx.expected_understanding[:3], ctx.concept_name, ctx.project_name]:
            if concept_pt and concept_pt not in key_points:
                key_points.append(concept_pt)
    else:
        for item in selected_items:
            if item.symbol_name and item.symbol_name not in key_points:
                key_points.append(item.symbol_name)
            if item.file_path and item.file_path not in key_points:
                key_points.append(item.file_path)
        for mod in ctx.target_modules[:2]:
            if mod not in key_points:
                key_points.append(mod)
        if not key_points:
            key_points.append(ctx.concept_name)

    return (
        EvaluationRubric(
            criteria=criteria,
            key_points=key_points,
            max_score=10.0,
            stage=ctx.stage.value,
            investigation_angle=payload.investigation_angle or ctx.angle.value,
            question_intent=payload.question_intent,
            applicable_dimensions=applicable_dims,
            dimension_weights=dim_weights,
            expected_concepts=list(criteria),
        ),
        code_refs,
    )


_SYNC_BRIDGE_EXECUTOR = ThreadPoolExecutor(
    max_workers=4,
    thread_name_prefix="grillme-llm-bridge",
)
atexit.register(lambda: _SYNC_BRIDGE_EXECUTOR.shutdown(wait=False))


def _run_coro_sync(coro: Any) -> Any:
    """Execute an async coroutine safely from synchronous LangGraph nodes.

    Uses a bounded bridge pool when invoked from inside an active event loop so
    concurrent requests cannot spawn unbounded threads.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    future = _SYNC_BRIDGE_EXECUTOR.submit(asyncio.run, coro)
    return future.result()


class ConversationalQuestionGenerator:
    """Generates, validates, and safely falls back for Phase 7D interview questions."""

    def __init__(
        self,
        llm_provider: BaseLLMProvider | None,
        max_validation_retries: int | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        self.llm_provider = llm_provider
        raw_retries = (
            settings.question_generation_max_retries
            if max_validation_retries is None
            else max_validation_retries
        )
        # Enforce at most 1 corrective regeneration request
        self.max_validation_retries = max(0, min(1, raw_retries))
        self.timeout_seconds = (
            settings.question_generation_timeout_seconds
            if timeout_seconds is None
            else timeout_seconds
        )

    async def agenerate(
        self,
        ctx: QuestionGenerationContext,
        blueprint: InterviewBlueprint | None = None,
    ) -> tuple[GeneratedQuestionPayload, GenerationMetrics]:
        """Generate a validated conversational question with bounded retry and safe fallback."""
        start = time.perf_counter()
        provider_name = type(self.llm_provider).__name__ if self.llm_provider else "none"
        metrics = GenerationMetrics(provider=provider_name)

        if self.llm_provider is None:
            metrics.fallback_used = True
            metrics.fallback_reason = "llm_provider_unavailable"
            metrics.latency_ms = round((time.perf_counter() - start) * 1000, 2)
            return build_aligned_fallback_question(ctx), metrics

        try:
            healthy = await self.llm_provider.health_check()
        except Exception:
            healthy = False
        if not healthy:
            metrics.fallback_used = True
            metrics.fallback_reason = "provider_not_configured"
            metrics.latency_ms = round((time.perf_counter() - start) * 1000, 2)
            return build_aligned_fallback_question(ctx), metrics

        corrective_feedback: list[str] | None = None
        total_attempts = 1 + self.max_validation_retries
        max_total_http_budget = 3
        http_attempts_used = 0
        deadline = start + max(0.5, float(self.timeout_seconds))

        for attempt_idx in range(total_attempts):
            remaining_budget = deadline - time.perf_counter()
            if remaining_budget <= 0.05 or http_attempts_used >= max_total_http_budget:
                metrics.fallback_used = True
                metrics.fallback_reason = (
                    "generation_timeout"
                    if remaining_budget <= 0.05
                    else "http_budget_exhausted"
                )
                metrics.latency_ms = round((time.perf_counter() - start) * 1000, 2)
                logger.warning(
                    "Question generation overall budget exhausted; using aligned fallback."
                )
                return build_aligned_fallback_question(ctx), metrics

            system_instruction, user_prompt = format_generation_prompt(
                ctx, corrective_feedback=corrective_feedback
            )
            # Enforce a combined ceiling of <= 3 total HTTP attempts across transport &
            # corrective retries to eliminate nested (4 x 2 = 8) retry multiplication.
            max_transport_for_attempt = max(0, max_total_http_budget - http_attempts_used - 1)
            provider_retries = getattr(self.llm_provider, "max_retries", None)
            if isinstance(provider_retries, int):
                max_transport_for_attempt = min(max_transport_for_attempt, max(0, provider_retries))

            request = LLMRequest(
                prompt=user_prompt,
                system_instruction=system_instruction,
                temperature=0.35 if attempt_idx == 0 else 0.15,
                max_tokens=512,
                schema_version="question_gen.v1",
                max_retries_override=max_transport_for_attempt,
                wall_deadline_seconds=remaining_budget,
            )

            try:
                payload, llm_resp = await asyncio.wait_for(
                    self.llm_provider.generate_structured(request, GeneratedQuestionPayload),
                    timeout=remaining_budget,
                )
            except TimeoutError:
                metrics.fallback_used = True
                metrics.fallback_reason = "generation_timeout"
                metrics.latency_ms = round((time.perf_counter() - start) * 1000, 2)
                logger.warning("Question generation timed out; using aligned fallback.")
                return build_aligned_fallback_question(ctx), metrics
            except Exception as exc:
                metrics.fallback_used = True
                metrics.fallback_reason = type(exc).__name__
                metrics.latency_ms = round((time.perf_counter() - start) * 1000, 2)
                logger.warning(
                    "Question generation provider failed (%s); using aligned fallback.",
                    type(exc).__name__,
                )
                return build_aligned_fallback_question(ctx), metrics

            raw_dict = llm_resp.raw if isinstance(llm_resp.raw, dict) else {}
            attempt_http = int(
                raw_dict.get("_http_attempts")
                or getattr(self.llm_provider, "last_http_attempts", 1)
                or 1
            )
            http_attempts_used += max(1, attempt_http)
            metrics.model = llm_resp.model or metrics.model
            metrics.prompt_tokens += llm_resp.usage.prompt_tokens
            metrics.completion_tokens += llm_resp.usage.completion_tokens
            metrics.total_tokens += llm_resp.usage.total_tokens

            validation = validate_generated_question(payload, ctx, blueprint=blueprint)
            if validation.is_valid:
                metrics.latency_ms = round((time.perf_counter() - start) * 1000, 2)
                logger.info(
                    "Generated conversational question "
                    "(model=%s, latency_ms=%.1f, tokens=%d, retries=%d)",
                    metrics.model or "unknown",
                    metrics.latency_ms,
                    metrics.total_tokens,
                    metrics.retry_count,
                )
                return payload, metrics

            metrics.validation_failures.extend(validation.reasons)
            has_budget = (deadline - time.perf_counter()) > 0.25
            if attempt_idx < self.max_validation_retries and has_budget:
                metrics.retry_count += 1
                corrective_feedback = validation.reasons
                continue

            metrics.fallback_used = True
            metrics.fallback_reason = "validation_failed_after_retry"
            metrics.latency_ms = round((time.perf_counter() - start) * 1000, 2)
            logger.warning(
                "Generated question failed validation after retry (%s); using aligned fallback.",
                "; ".join(validation.reasons[:2]),
            )
            return build_aligned_fallback_question(ctx), metrics

        metrics.fallback_used = True
        metrics.fallback_reason = "exhausted_attempts"
        metrics.latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return build_aligned_fallback_question(ctx), metrics

    async def _agenerate_and_cleanup_loop_client(
        self,
        ctx: QuestionGenerationContext,
        blueprint: InterviewBlueprint | None = None,
    ) -> tuple[GeneratedQuestionPayload, GenerationMetrics]:
        """Run agenerate() inside an ephemeral sync-bridge loop and close loop-local clients."""
        try:
            return await self.agenerate(ctx, blueprint=blueprint)
        finally:
            close_loop_fn = getattr(self.llm_provider, "aclose_current_loop", None)
            if callable(close_loop_fn):
                try:
                    await close_loop_fn()
                except Exception:
                    pass

    def generate(
        self,
        ctx: QuestionGenerationContext,
        blueprint: InterviewBlueprint | None = None,
    ) -> tuple[GeneratedQuestionPayload, GenerationMetrics]:
        """Synchronous wrapper for agenerate(), safe from both sync and async threads."""
        return cast(
            tuple[GeneratedQuestionPayload, GenerationMetrics],
            _run_coro_sync(self._agenerate_and_cleanup_loop_client(ctx, blueprint=blueprint)),
        )
