"""Structured conversation memory controller persisted via LangGraph checkpoints."""

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.app.intelligence.blueprint import (
    HYBRID_STAGE_ORDER,
    BlueprintConcept,
    InterviewBlueprint,
    InterviewStage,
)
from backend.app.intelligence.coverage import (
    ConceptCoverageTracker,
    ConceptStatus,
    UnderstandingStatus,
)

QuestionAlignment = Literal["aligned", "diverged", "unmapped"]


class TurnMemoryEntry(BaseModel):
    """Structured memory record for a completed interview turn."""

    turn_index: int
    stage: InterviewStage
    concept_id: str
    planned_concept_id: str | None = None
    actual_concept_id: str | None = None
    question_alignment: QuestionAlignment = "aligned"
    topic: str
    objective: str = ""
    angle: str = ""
    question: str
    candidate_answer: str
    score: float = 0.0
    is_follow_up: bool = False
    follow_up_count: int = 0
    evidence_used: list[str] = Field(default_factory=list)


class TechnicalClaimRecord(BaseModel):
    """Tracked technical claim made by a candidate and its verification outcome."""

    claim_id: str
    statement: str
    category: str = "implementation"
    verdict: str = "unverified_insufficient_evidence"
    turn_index: int
    concept_id: str
    contradiction_detail: str | None = None
    citations: list[str] = Field(default_factory=list)
    resolved: bool = False


class FollowUpOpportunity(BaseModel):
    """Queued follow-up inquiry triggered by gaps, weak answers, or contradictions."""

    opportunity_id: str
    concept_id: str
    stage: InterviewStage
    reason: str
    target_angle: str
    source_turn_index: int
    priority: int = Field(default=1, ge=1, le=3)
    resolved: bool = False
    deferred: bool = False


class RevisitRecord(BaseModel):
    """Audit trail explaining why a concept or module was revisited."""

    concept_id: str
    modules: list[str] = Field(default_factory=list)
    turn_index: int
    reason: str
    angle: str


class ConversationMemoryState(BaseModel):
    """Complete serializable interview memory state covering history, understanding, and plan."""

    # A. Conversation history
    turns: list[TurnMemoryEntry] = Field(default_factory=list)
    asked_questions: list[str] = Field(default_factory=list)
    current_stage: InterviewStage = Field(default=InterviewStage.PROJECT_UNDERSTANDING)
    current_topic: str | None = None
    current_concept_id: str | None = None
    previous_objectives: list[str] = Field(default_factory=list)

    # B. Candidate understanding
    confident_concepts: list[str] = Field(default_factory=list)
    conceptual_concepts: list[str] = Field(default_factory=list)
    partial_concepts: list[str] = Field(default_factory=list)
    misunderstood_concepts: list[str] = Field(default_factory=list)
    reported_motivations: list[str] = Field(default_factory=list)
    claims: list[TechnicalClaimRecord] = Field(default_factory=list)
    unsupported_claims: list[TechnicalClaimRecord] = Field(default_factory=list)
    contradictions: list[TechnicalClaimRecord] = Field(default_factory=list)
    unresolved_explanations: list[str] = Field(default_factory=list)

    # C. Investigation history
    explored_concepts: list[str] = Field(default_factory=list)
    investigated_modules: dict[str, list[str]] = Field(default_factory=dict)
    revisit_history: list[RevisitRecord] = Field(default_factory=list)
    follow_up_queue: list[FollowUpOpportunity] = Field(default_factory=list)
    deferred_concepts: list[str] = Field(default_factory=list)
    deferral_reasons: dict[str, str] = Field(default_factory=dict)

    # D. Interview progression
    completed_stages: list[InterviewStage] = Field(default_factory=list)
    pending_concepts: list[str] = Field(default_factory=list)
    remaining_objectives: list[str] = Field(default_factory=list)
    next_priorities: list[str] = Field(default_factory=list)

    # Embedded coverage map
    coverage: dict[str, Any] = Field(default_factory=dict)


def _append_unique(items: list[str], value: str) -> list[str]:
    cleaned = value.strip()
    if cleaned and cleaned not in items:
        return [*items, cleaned]
    return items


def _push_recent_unique(items: list[str], value: str) -> list[str]:
    """Append item to tail while keeping the list duplicate-free so recency slicing is accurate."""
    cleaned = value.strip()
    if not cleaned:
        return items
    filtered = [x for x in items if x != cleaned]
    return [*filtered, cleaned]


_HYPOTHETICAL_MODALS_RE = re.compile(
    r"\b(?:if we|suppose|imagine|what if|hypothetical|could instead|would instead|"
    r"alternatively|in the future|we considered)\b",
    re.IGNORECASE,
)
_SELF_CORRECTION_RE = re.compile(
    r"\b(?:correction|i misspoke|to clarify|actually wait|earlier i said|"
    r"revising my earlier|what i meant)\b",
    re.IGNORECASE,
)
_PERSISTENCE_AFFIRM_RE = re.compile(
    r"\b(?:store|stores|stored|persist|persists|persisted|save|saves|saved|checkpoint\w*|"
    r"write|writes|written)\b.{0,40}\b(?:sqlite\w*|postgres\w*|database|db|disk|storage)\b",
    re.IGNORECASE,
)
_PERSISTENCE_DENY_RE = re.compile(
    r"\b(?:no persistent|no persistence|without persistence|no conversation storage|"
    r"not persisted|isn't persisted|doesn't persist|does not persist|never stored|"
    r"only in ram|in-memory only|strictly in memory|stateless)\b",
    re.IGNORECASE,
)
_AUTH_AFFIRM_RE = re.compile(
    r"\b(?:require\w*|enforce\w*|verify|verifies|validates?)\b.{0,35}"
    r"\b(?:auth\w*|jwt|token|session|api key)\b",
    re.IGNORECASE,
)
_AUTH_DENY_RE = re.compile(
    r"\b(?:no authentication|without authentication|no auth|unauthenticated|skips? auth)\b",
    re.IGNORECASE,
)


def _component_scope_tag(text_lower: str) -> str:
    """Distinguish coarse component scopes so frontend vs backend statements don't falsely clash."""
    has_frontend = bool(
        re.search(r"\b(?:frontend|browser|react|client-side|ui)\b", text_lower)
    )
    has_backend_storage = bool(
        re.search(
            r"\b(?:backend|server|database|sqlite\w*|postgres\w*|checkpoint\w*)\b",
            text_lower,
        )
    )
    if has_frontend and not has_backend_storage:
        return "client"
    if has_backend_storage and not has_frontend:
        return "server"
    return "shared"


def _score_concept_match(
    concept: BlueprintConcept,
    question_lower: str,
    topic_lower: str,
) -> tuple[int, bool]:
    """Score how strongly a generated question targets a specific BlueprintConcept."""
    score = 0
    explicit_module_hit = False

    for mod in concept.relevant_modules:
        mod_lower = mod.lower()
        basename = mod_lower.rsplit("/", 1)[-1]
        if mod_lower and mod_lower in question_lower:
            score += 4
            explicit_module_hit = True
        elif basename and len(basename) >= 5 and basename in question_lower:
            score += 3
            explicit_module_hit = True

    for ev in concept.evidence_references:
        if ":" in ev:
            sym = ev.split(":")[-1].strip().lower()
            if len(sym) >= 4 and sym in question_lower:
                score += 2
                explicit_module_hit = True

    if concept.name.lower() in question_lower or concept.name.lower() == topic_lower:
        score += 2

    return score, explicit_module_hit


def resolve_question_concept_alignment(
    blueprint: InterviewBlueprint | None,
    planned_concept_id: str | None,
    question_text: str,
    topic: str | None = None,
) -> tuple[str | None, QuestionAlignment]:
    """Detect whether an actual generated question aligns with the planned concept.

    Prevents attributing coverage for a code-specific question (e.g. from MockInterviewEngine)
    to an unrelated Stage 1/2/3 planned concept when the actual question probed a specific
    module or symbol owned by a different BlueprintConcept.
    """
    if blueprint is None:
        if planned_concept_id:
            return planned_concept_id, "aligned"
        return None, "unmapped"

    q_lower = (question_text or "").lower()
    t_lower = (topic or "").lower()
    planned = blueprint.get_concept(planned_concept_id) if planned_concept_id else None

    best_concept: BlueprintConcept | None = None
    best_score = 0
    best_module_hit = False

    for concept in blueprint.concepts:
        score, mod_hit = _score_concept_match(concept, q_lower, t_lower)
        if score > best_score:
            best_score = score
            best_concept = concept
            best_module_hit = mod_hit

    if planned is None:
        if best_concept is not None and best_score >= 2:
            return best_concept.concept_id, "aligned"
        return None, "unmapped"

    planned_score, planned_mod_hit = _score_concept_match(planned, q_lower, t_lower)

    # Detect explicit code-focused divergence (e.g. "In `file.py`, examine `Symbol`...")
    is_code_probe = ("in `" in q_lower and "examine" in q_lower) or (
        "in `" in q_lower and "design structure" in q_lower
    )

    if (
        best_concept is not None
        and best_concept.concept_id != planned.concept_id
        and best_module_hit
        and (not planned_mod_hit or (is_code_probe and planned.stage != best_concept.stage))
        and best_score >= planned_score + 2
    ):
        return best_concept.concept_id, "diverged"

    if is_code_probe and not planned_mod_hit and best_score == 0:
        return None, "unmapped"

    return planned.concept_id, "aligned"


class ConversationMemoryController:
    """Manages structured interview memory and concept coverage across LangGraph turns."""

    def __init__(
        self,
        state: ConversationMemoryState,
        coverage: ConceptCoverageTracker,
    ) -> None:
        self.state = state
        self.coverage = coverage
        self._sync_coverage_into_state()

    @classmethod
    def initialize(
        cls,
        blueprint: InterviewBlueprint,
        initial_topic: str | None = None,
    ) -> "ConversationMemoryController":
        """Create a fresh ConversationMemoryController from an InterviewBlueprint."""
        coverage = ConceptCoverageTracker.from_blueprint(blueprint)
        first_stage = (
            blueprint.concepts[0].stage
            if blueprint.concepts
            else InterviewStage.PROJECT_UNDERSTANDING
        )
        pending = list(blueprint.suggested_investigation_order)
        objectives = [
            obj
            for concept in blueprint.concepts
            for obj in concept.expected_understanding[:1]
            if obj.strip()
        ]
        priorities = [c.concept_id for c in blueprint.concepts if c.priority == 1]

        state = ConversationMemoryState(
            current_stage=first_stage,
            current_topic=initial_topic,
            current_concept_id=pending[0] if pending else None,
            pending_concepts=pending,
            remaining_objectives=objectives,
            next_priorities=priorities,
            coverage=coverage.to_dict(),
        )
        return cls(state=state, coverage=coverage)

    def _sync_coverage_into_state(self) -> None:
        """Keep embedded coverage dictionary and derived understanding lists synchronized."""
        self.state.coverage = self.coverage.to_dict()

        confident: list[str] = []
        conceptual: list[str] = []
        partial: list[str] = []
        misunderstood: list[str] = []
        explored: list[str] = []
        pending: list[str] = []
        motivations: list[str] = list(self.state.reported_motivations)

        for cid, rec in self.coverage.records.items():
            if rec.exploration_count > 0 or rec.status not in (
                ConceptStatus.NOT_EXPLORED,
                ConceptStatus.INTRODUCED,
            ):
                explored.append(cid)
            else:
                pending.append(cid)

            if rec.understanding_status == UnderstandingStatus.CONFIDENT:
                confident.append(cid)
            elif rec.understanding_status == UnderstandingStatus.CONCEPTUAL_ONLY:
                conceptual.append(cid)
            elif rec.understanding_status == UnderstandingStatus.PARTIAL:
                partial.append(cid)
            elif rec.understanding_status == UnderstandingStatus.MISUNDERSTOOD:
                misunderstood.append(cid)

            for mot in rec.reported_motivations:
                motivations = _append_unique(motivations, mot)

        self.state.confident_concepts = confident
        self.state.conceptual_concepts = conceptual
        self.state.partial_concepts = partial
        self.state.misunderstood_concepts = misunderstood
        self.state.reported_motivations = motivations
        self.state.explored_concepts = explored
        self.state.pending_concepts = pending

    def record_question_planned(
        self,
        stage: InterviewStage,
        concept_id: str,
        topic: str,
        objective: str,
        angle: str,
        target_modules: list[str] | None = None,
        revisit_reason: str | None = None,
        turn_index: int | None = None,
    ) -> None:
        """Record an upcoming investigation objective before candidate response."""
        self.state.current_stage = stage
        self.state.current_topic = topic
        self.state.current_concept_id = concept_id
        self.state.previous_objectives = _append_unique(self.state.previous_objectives, objective)

        rec = self.coverage.get_record(concept_id)
        if rec is None:
            self.coverage.ensure_concept(
                concept_id=concept_id,
                concept_name=topic,
                stage=stage,
                associated_modules=target_modules,
            )
        self.coverage.mark_introduced(concept_id, angle=angle, objective=objective)

        if revisit_reason:
            effective_turn = turn_index if turn_index is not None else len(self.state.turns)
            self.state.revisit_history.append(
                RevisitRecord(
                    concept_id=concept_id,
                    modules=list(target_modules or []),
                    turn_index=effective_turn,
                    reason=revisit_reason,
                    angle=angle,
                )
            )

        self._sync_coverage_into_state()

    def record_turn_outcome(
        self,
        turn_index: int,
        question: str,
        candidate_answer: str,
        evaluation_data: dict[str, Any] | None = None,
        stage: InterviewStage | None = None,
        concept_id: str | None = None,
        topic: str | None = None,
        objective: str = "",
        angle: str = "",
        context_chunks: list[dict[str, Any]] | None = None,
        is_follow_up: bool = False,
        blueprint: InterviewBlueprint | None = None,
        actual_concept_id: str | None = None,
        question_alignment: QuestionAlignment | None = None,
        follow_up_count: int = 0,
    ) -> None:
        """Record a completed Q&A turn, candidate claims, gaps, and coverage progression.

        Idempotent on retries of the same
        (turn_index, is_follow_up, follow_up_count, question, candidate_answer).
        Respects planned-vs-actual question alignment so diverged/unmapped questions do not
        falsely mark an unasked planned concept as explored or understood.
        """
        for existing_turn in self.state.turns:
            if (
                existing_turn.turn_index == turn_index
                and existing_turn.is_follow_up == is_follow_up
                and existing_turn.follow_up_count == follow_up_count
                and existing_turn.question == question
                and existing_turn.candidate_answer == candidate_answer
            ):
                return

        eval_dict = evaluation_data or {}
        planned_concept_id = concept_id or self.state.current_concept_id
        eff_stage = stage or self.state.current_stage
        eff_topic = topic or self.state.current_topic or "General"

        if actual_concept_id is not None or question_alignment is not None:
            resolved_actual = actual_concept_id
            alignment: QuestionAlignment = question_alignment or (
                "aligned" if resolved_actual else "unmapped"
            )
        elif blueprint is not None and question.strip():
            resolved_actual, alignment = resolve_question_concept_alignment(
                blueprint=blueprint,
                planned_concept_id=planned_concept_id,
                question_text=question,
                topic=eff_topic,
            )
        else:
            resolved_actual = planned_concept_id
            alignment = "aligned" if resolved_actual else "unmapped"

        if alignment == "unmapped" or resolved_actual is None:
            eff_concept_id = f"unmapped_turn_{turn_index}"
        else:
            eff_concept_id = resolved_actual
            if blueprint is not None:
                actual_bp = blueprint.get_concept(eff_concept_id)
                if actual_bp is not None:
                    eff_stage = actual_bp.stage

        score_raw = eval_dict.get("overall_score")
        if score_raw is None:
            score_raw = eval_dict.get("overall_turn_score")
        score = float(score_raw) if isinstance(score_raw, (int, float)) else 0.0

        # Gather compact evidence references (never storing full raw code chunk text)
        evidence_used: list[str] = []
        for chunk in context_chunks or []:
            fp = str(chunk.get("file_path") or "").strip()
            sym = str(chunk.get("symbol_name") or "").strip()
            if fp:
                ref = f"{fp}:{sym}" if sym else fp
                if ref not in evidence_used:
                    evidence_used.append(ref)

                # Track investigated modules and angles
                mod_angles = self.state.investigated_modules.get(fp, [])
                angle_label = angle or eff_stage.value
                if angle_label not in mod_angles:
                    self.state.investigated_modules[fp] = [*mod_angles, angle_label]

        # Record history (keep most recent order so recency slices never lose repeated prompts)
        if question.strip():
            self.state.asked_questions = _push_recent_unique(self.state.asked_questions, question)
        if objective.strip():
            self.state.previous_objectives = _append_unique(
                self.state.previous_objectives, objective
            )

        self.state.turns.append(
            TurnMemoryEntry(
                turn_index=turn_index,
                stage=eff_stage,
                concept_id=eff_concept_id,
                planned_concept_id=planned_concept_id,
                actual_concept_id=resolved_actual,
                question_alignment=alignment,
                topic=eff_topic,
                objective=objective,
                angle=angle,
                question=question,
                candidate_answer=candidate_answer,
                score=score,
                is_follow_up=is_follow_up,
                follow_up_count=follow_up_count,
                evidence_used=evidence_used,
            )
        )

        # Update coverage ONLY for aligned/mapped concepts (never credit unasked planned ones)
        if alignment == "unmapped" or resolved_actual is None:
            self._ingest_claims_and_gaps(
                eval_dict=eval_dict,
                turn_index=turn_index,
                concept_id=eff_concept_id,
                stage=eff_stage,
                updated_cov_status=ConceptStatus.EXPLORED,
                score=score,
                candidate_answer=candidate_answer,
                angle=angle,
                is_follow_up=is_follow_up,
            )
            self._sync_coverage_into_state()
            return

        updated_cov = self.coverage.record_exploration(
            concept_id=eff_concept_id,
            evaluation_data=eval_dict,
            candidate_answer=candidate_answer,
            angle=angle or None,
            objective=objective or None,
        )

        prev_contra_len = len(self.state.contradictions)

        # Extract claims, verifications, discrepancies, and cross-turn contradictions
        self._ingest_claims_and_gaps(
            eval_dict=eval_dict,
            turn_index=turn_index,
            concept_id=eff_concept_id,
            stage=eff_stage,
            updated_cov_status=updated_cov.status,
            score=score,
            candidate_answer=candidate_answer,
            angle=angle,
            is_follow_up=is_follow_up,
        )

        # Update remaining objectives and stage completion
        if updated_cov.status == ConceptStatus.UNDERSTOOD and blueprint is not None:
            bp_concept = blueprint.get_concept(eff_concept_id)
            if bp_concept:
                self.state.remaining_objectives = [
                    obj
                    for obj in self.state.remaining_objectives
                    if obj not in bp_concept.expected_understanding
                ]

        # Resolve open follow-up opportunities and reconciled contradictions when answered cleanly
        has_new_contradiction = bool(eval_dict.get("discrepancies")) or (
            len(self.state.contradictions) > prev_contra_len
        )
        reconciled_contradiction = bool(
            not has_new_contradiction
            and (score >= 6.0 or _SELF_CORRECTION_RE.search(candidate_answer or ""))
            and (is_follow_up or angle == "contradiction_resolution")
        )
        if updated_cov.status == ConceptStatus.UNDERSTOOD or reconciled_contradiction:
            for opp in self.state.follow_up_queue:
                if not opp.resolved and (
                    opp.concept_id == eff_concept_id
                    or (reconciled_contradiction and opp.target_angle == "contradiction_resolution")
                ):
                    opp.resolved = True
            if reconciled_contradiction or updated_cov.status == ConceptStatus.UNDERSTOOD:
                for cr in self.state.contradictions:
                    if not cr.resolved and (
                        cr.concept_id == eff_concept_id or angle == "contradiction_resolution"
                    ):
                        cr.resolved = True
            if updated_cov.status == ConceptStatus.UNDERSTOOD:
                for uc in self.state.unsupported_claims:
                    if not uc.resolved and uc.concept_id == eff_concept_id:
                        uc.resolved = True

        # Refresh stage completion markers if blueprint supplied
        if blueprint is not None:
            self._refresh_stage_progression(blueprint)

        self._sync_coverage_into_state()

    def _ingest_claims_and_gaps(
        self,
        eval_dict: dict[str, Any],
        turn_index: int,
        concept_id: str,
        stage: InterviewStage,
        updated_cov_status: ConceptStatus,
        score: float,
        candidate_answer: str = "",
        angle: str = "",
        is_follow_up: bool = False,
    ) -> None:
        raw_claims = eval_dict.get("claims") or []
        raw_verifs = eval_dict.get("verifications") or []
        raw_discs = eval_dict.get("discrepancies") or []
        weaknesses = [str(w).strip() for w in (eval_dict.get("weaknesses") or []) if str(w).strip()]

        verif_by_claim: dict[str, dict[str, Any]] = {}
        for v in raw_verifs:
            if isinstance(v, dict) and v.get("claim_id"):
                verif_by_claim[str(v["claim_id"])] = v

        newly_added_claims: list[TechnicalClaimRecord] = []
        for idx, c in enumerate(raw_claims):
            if not isinstance(c, dict):
                continue
            cid = str(c.get("claim_id") or f"t{turn_index}_c{idx + 1}")
            stmt = str(c.get("statement") or "").strip()
            if not stmt:
                continue
            cat = str(c.get("category") or "implementation")
            verif = verif_by_claim.get(cid, {})
            verdict = str(verif.get("verdict") or "unverified_insufficient_evidence").lower()
            contradiction_detail = (
                str(verif["contradiction_detail"]) if verif.get("contradiction_detail") else None
            )
            citations = [
                str(cit.get("file_path") or "")
                for cit in (verif.get("citations") or [])
                if isinstance(cit, dict) and cit.get("file_path")
            ]

            record = TechnicalClaimRecord(
                claim_id=cid,
                statement=stmt,
                category=cat,
                verdict=verdict,
                turn_index=turn_index,
                concept_id=concept_id,
                contradiction_detail=contradiction_detail,
                citations=citations,
            )
            self.state.claims.append(record)
            newly_added_claims.append(record)

            if verdict == "contradicted":
                if not any(
                    not cr.resolved and cr.statement.strip().lower() == stmt.lower()
                    for cr in self.state.contradictions
                ):
                    self.state.contradictions.append(record)
                detail = contradiction_detail or "differs from code"
                self._enqueue_follow_up(
                    concept_id=concept_id,
                    stage=stage,
                    reason=f"Contradicted claim: '{stmt}' ({detail})",
                    target_angle="contradiction_resolution",
                    source_turn_index=turn_index,
                    priority=1,
                )
            elif verdict == "unverified_insufficient_evidence":
                ev_basis = str(verif.get("evidence_basis") or "").lower()
                if ev_basis == "candidate_reported":
                    self.state.reported_motivations = _append_unique(
                        self.state.reported_motivations,
                        f"Candidate-reported motivation: {stmt}",
                    )
                else:
                    if not any(
                        uc.statement.strip().lower() == stmt.lower()
                        for uc in self.state.unsupported_claims
                    ):
                        self.state.unsupported_claims.append(record)
                    self.state.unresolved_explanations = _append_unique(
                        self.state.unresolved_explanations,
                        f"Unsupported claim on {concept_id}: {stmt}",
                    )
                    if ev_basis == "unsupported" or not weaknesses or score < 7.0:
                        self._enqueue_follow_up(
                            concept_id=concept_id,
                            stage=stage,
                            reason=f"Verify unsupported claim: '{stmt}'",
                            target_angle="gap_clarification",
                            source_turn_index=turn_index,
                            priority=2,
                        )

        # Cross-turn candidate-to-candidate contradiction check (non-consecutive turns)
        if candidate_answer and not (is_follow_up and _SELF_CORRECTION_RE.search(candidate_answer)):
            self._detect_cross_turn_contradictions(
                candidate_answer=candidate_answer,
                new_claims=newly_added_claims,
                turn_index=turn_index,
                concept_id=concept_id,
                stage=stage,
            )

        # Also enqueue explicit discrepancies even if claims list was omitted
        for d in raw_discs:
            if not isinstance(d, dict):
                continue
            claimed = str(d.get("claimed_assertion") or "").strip()
            explanation = str(d.get("explanation") or "").strip()
            if claimed and not any(
                cr.statement == claimed and cr.turn_index == turn_index
                for cr in self.state.contradictions
            ):
                disc_record = TechnicalClaimRecord(
                    claim_id=str(d.get("claim_id") or f"disc_t{turn_index}"),
                    statement=claimed,
                    category="discrepancy",
                    verdict="contradicted",
                    turn_index=turn_index,
                    concept_id=concept_id,
                    contradiction_detail=explanation or None,
                    citations=[
                        str(cit.get("file_path") or "")
                        for cit in (d.get("evidence_citations") or [])
                        if isinstance(cit, dict) and cit.get("file_path")
                    ],
                )
                self.state.contradictions.append(disc_record)
                self._enqueue_follow_up(
                    concept_id=concept_id,
                    stage=stage,
                    reason=f"Discrepancy on '{claimed}': {explanation}",
                    target_angle="contradiction_resolution",
                    source_turn_index=turn_index,
                    priority=1,
                )

        if updated_cov_status in (
            ConceptStatus.REQUIRES_FOLLOW_UP,
            ConceptStatus.NEEDS_CLARIFICATION,
        ):
            for weak in weaknesses[:2]:
                self.state.unresolved_explanations = _append_unique(
                    self.state.unresolved_explanations,
                    f"{concept_id}: {weak}",
                )
            if not any(
                opp.concept_id == concept_id
                and opp.source_turn_index == turn_index
                and not opp.resolved
                for opp in self.state.follow_up_queue
            ):
                reason = (
                    weaknesses[0]
                    if weaknesses
                    else f"Partial or unclear explanation on {concept_id} (score {score:.1f}/10)"
                )
                self._enqueue_follow_up(
                    concept_id=concept_id,
                    stage=stage,
                    reason=reason,
                    target_angle="gap_clarification",
                    source_turn_index=turn_index,
                    priority=1 if score < 5.5 else 2,
                )

    def _detect_cross_turn_contradictions(
        self,
        *,
        candidate_answer: str,
        new_claims: list[TechnicalClaimRecord],
        turn_index: int,
        concept_id: str,
        stage: InterviewStage,
    ) -> None:
        """Detect polarity reversals across non-consecutive candidate turns on shared facets."""
        if _SELF_CORRECTION_RE.search(candidate_answer):
            return

        earlier_claims = [
            cl
            for cl in self.state.claims
            if cl.turn_index < turn_index and cl.verdict != "contradicted"
        ]
        if not earlier_claims:
            return

        candidate_sentences = [
            c.statement for c in new_claims
        ] or [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", candidate_answer) if s.strip()]

        facet_pairs = (
            ("persistence", _PERSISTENCE_AFFIRM_RE, _PERSISTENCE_DENY_RE),
            ("authentication", _AUTH_AFFIRM_RE, _AUTH_DENY_RE),
        )

        for stmt in candidate_sentences:
            stmt_low = stmt.lower()
            if _HYPOTHETICAL_MODALS_RE.search(stmt_low):
                continue
            new_scope = _component_scope_tag(stmt_low)

            for facet_name, affirm_re, deny_re in facet_pairs:
                new_affirms = bool(affirm_re.search(stmt)) and not bool(deny_re.search(stmt))
                new_denies = bool(deny_re.search(stmt))
                if not new_affirms and not new_denies:
                    continue

                for prev in earlier_claims:
                    prev_low = prev.statement.lower()
                    if _HYPOTHETICAL_MODALS_RE.search(prev_low):
                        continue
                    prev_scope = _component_scope_tag(prev_low)
                    if new_scope != "shared" and prev_scope != "shared" and new_scope != prev_scope:
                        continue
                    prev_affirms = bool(affirm_re.search(prev.statement)) and not bool(
                        deny_re.search(prev.statement)
                    )
                    prev_denies = bool(deny_re.search(prev.statement))

                    conflicts = (new_denies and prev_affirms) or (new_affirms and prev_denies)
                    if not conflicts:
                        continue

                    detail = (
                        f"Cross-turn {facet_name} conflict with Turn {prev.turn_index}: "
                        f"earlier stated '{prev.statement[:100]}'"
                    )
                    if any(
                        not cr.resolved and cr.statement.strip().lower() == stmt.strip().lower()
                        for cr in self.state.contradictions
                    ):
                        break
                    cross_rec = TechnicalClaimRecord(
                        claim_id=f"xturn_{facet_name}_t{turn_index}",
                        statement=stmt,
                        category="cross_turn_contradiction",
                        verdict="contradicted",
                        turn_index=turn_index,
                        concept_id=concept_id,
                        contradiction_detail=detail,
                    )
                    self.state.contradictions.append(cross_rec)
                    self._enqueue_follow_up(
                        concept_id=concept_id,
                        stage=stage,
                        reason=f"Cross-turn contradiction on {facet_name}: '{stmt}' ({detail})",
                        target_angle="contradiction_resolution",
                        source_turn_index=turn_index,
                        priority=1,
                    )
                    break

    def _enqueue_follow_up(
        self,
        concept_id: str,
        stage: InterviewStage,
        reason: str,
        target_angle: str,
        source_turn_index: int,
        priority: int = 2,
    ) -> None:
        # Deduplicate unresolved follow-ups per concept_id so retries/loops don't stack
        for existing in self.state.follow_up_queue:
            if not existing.resolved and existing.concept_id == concept_id:
                if priority < existing.priority:
                    existing.priority = priority
                    existing.target_angle = target_angle
                if reason and reason not in existing.reason:
                    existing.reason = reason
                existing.source_turn_index = source_turn_index
                return
        opp_id = f"fu_{concept_id}_{source_turn_index}_{len(self.state.follow_up_queue) + 1}"
        self.state.follow_up_queue.append(
            FollowUpOpportunity(
                opportunity_id=opp_id,
                concept_id=concept_id,
                stage=stage,
                reason=reason,
                target_angle=target_angle,
                source_turn_index=source_turn_index,
                priority=priority,
            )
        )

    def _refresh_stage_progression(self, blueprint: InterviewBlueprint) -> None:
        completed: list[InterviewStage] = []
        for stage in HYBRID_STAGE_ORDER:
            if stage == InterviewStage.ADAPTIVE_FOLLOW_UPS:
                continue
            if self.coverage.is_stage_sufficiently_covered(blueprint, stage):
                completed.append(stage)
        self.state.completed_stages = completed

        # Update next priorities with unresolved high-priority gaps + remaining P1 concepts
        priorities: list[str] = [opp.concept_id for opp in self.get_open_follow_ups()]
        for concept in blueprint.concepts:
            rec = self.coverage.get_record(concept.concept_id)
            if (
                concept.priority == 1
                and rec is not None
                and rec.status in (ConceptStatus.NOT_EXPLORED, ConceptStatus.INTRODUCED)
                and concept.concept_id not in priorities
            ):
                priorities.append(concept.concept_id)
        self.state.next_priorities = priorities

    def defer_concept(
        self, concept_id: str, reason: str = "Deferred by progression policy"
    ) -> None:
        """Record that a concept was intentionally deferred (e.g. missing prerequisite)."""
        self.state.deferred_concepts = _append_unique(self.state.deferred_concepts, concept_id)
        self.state.deferral_reasons[concept_id] = reason
        for opp in self.state.follow_up_queue:
            if opp.concept_id == concept_id and not opp.resolved:
                opp.deferred = True
        self._sync_coverage_into_state()

    def get_open_follow_ups(self) -> list[FollowUpOpportunity]:
        """Return active unresolved, non-deferred follow-up opportunities sorted by priority."""
        open_items = [
            opp for opp in self.state.follow_up_queue if not opp.resolved and not opp.deferred
        ]
        return sorted(open_items, key=lambda o: (o.priority, o.source_turn_index))

    def mark_stage_completed(self, stage: InterviewStage) -> None:
        """Mark a Hybrid stage as completed in progression history."""
        if stage not in self.state.completed_stages:
            self.state.completed_stages.append(stage)

    def to_dict(self) -> dict[str, Any]:
        """Serialize complete memory and coverage state for LangGraph SQLite checkpointing."""
        self._sync_coverage_into_state()
        return self.state.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ConversationMemoryController":
        """Restore ConversationMemoryController from a serialized LangGraph checkpoint dict."""
        state = ConversationMemoryState.model_validate(data)
        coverage = ConceptCoverageTracker.from_dict(state.coverage)
        return cls(state=state, coverage=coverage)
