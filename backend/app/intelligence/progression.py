"""Adaptive progression controller implementing the Hybrid 5-stage interview methodology."""

from typing import Literal

from pydantic import BaseModel, Field

from backend.app.intelligence.blueprint import (
    HYBRID_STAGE_ORDER,
    BlueprintConcept,
    InterviewBlueprint,
    InterviewStage,
)
from backend.app.intelligence.coverage import ConceptStatus, UnderstandingStatus
from backend.app.intelligence.diversity import (
    DEFAULT_ANGLE_ROTATION,
    DiversityAssessment,
    DiversityController,
    InvestigationAngle,
)
from backend.app.intelligence.memory import ConversationMemoryController, FollowUpOpportunity


class ProgressionDecision(BaseModel):
    """Structured planning decision produced by AdaptiveProgressionController.

    Directs context retrieval and downstream question planning without generating
    final natural-language interview questions.
    """

    action: Literal[
        "advance_concept",
        "follow_up_gap",
        "revisit_earlier_stage",
        "transition_stage",
        "exhausted_wrap_up",
    ]
    stage: InterviewStage
    concept_id: str
    concept_name: str
    topic: str
    objective: str
    angle: InvestigationAngle
    rag_query: str
    target_modules: list[str] = Field(default_factory=list)
    evidence_references: list[str] = Field(default_factory=list)
    is_follow_up: bool = False
    revisit_reason: str | None = None
    rationale: str = ""
    diversity_assessment: DiversityAssessment | None = None


def _infer_angle_from_reason(reason: str, default_angle: InvestigationAngle) -> InvestigationAngle:
    """Select a domain-specific investigation angle when a gap mentions security, errors, etc."""
    lower = reason.lower()
    if any(
        kw in lower for kw in ("security", "auth", "token", "injection", "permission", "secret")
    ):
        return InvestigationAngle.SECURITY_AND_BOUNDARIES
    if any(kw in lower for kw in ("concurren", "race", "async", "lock", "thread", "performance")):
        return InvestigationAngle.CONCURRENCY_AND_STATE
    if any(kw in lower for kw in ("error", "exception", "fail", "retry", "timeout", "recovery")):
        return InvestigationAngle.ERROR_HANDLING
    if any(kw in lower for kw in ("contradict", "discrepancy", "mismatch", "actually")):
        return InvestigationAngle.CONTRADICTION_RESOLUTION
    return default_angle


def _build_rag_query(
    concept: BlueprintConcept,
    angle: InvestigationAngle,
    preferred_topic: str | None = None,
) -> str:
    """Build a targeted RAG search query grounded in concept modules and angle."""
    parts: list[str] = [concept.name]
    if preferred_topic and preferred_topic.strip():
        parts.append(preferred_topic.strip())
    if concept.relevant_modules:
        parts.extend(concept.relevant_modules[:2])
    parts.append(angle.label)
    return " ".join(parts)


def _build_objective(
    concept: BlueprintConcept,
    angle: InvestigationAngle,
    gap_reason: str | None = None,
) -> str:
    """Formulate a structured technical investigation objective for the chosen angle."""
    if gap_reason:
        return f"Clarify and verify '{concept.name}' ({angle.label}): address '{gap_reason}'."
    if concept.expected_understanding:
        primary_goal = concept.expected_understanding[0]
        return f"Investigate '{concept.name}' from '{angle.label}' perspective: {primary_goal}"
    return f"Investigate '{concept.name}' focusing on {angle.label}."


class AdaptiveProgressionController:
    """Determines the next interview investigation target using blueprint, memory, and diversity."""

    def __init__(self, diversity_controller: DiversityController | None = None) -> None:
        self.diversity = diversity_controller or DiversityController()

    def plan_next_step(
        self,
        blueprint: InterviewBlueprint,
        memory: ConversationMemoryController,
        turn_index: int = 0,
        max_turns: int = 5,
        follow_up_count: int = 0,
        max_follow_ups: int = 2,
        preferred_initial_topic: str | None = None,
    ) -> ProgressionDecision:
        """Select the next investigation stage, concept, angle, and objective."""
        is_first_turn = turn_index == 0 and len(memory.state.turns) == 0
        uncovered_ids = memory.coverage.get_uncovered_concept_ids()
        has_uncovered_alternatives = len(uncovered_ids) > 0

        # ------------------------------------------------------------------
        # 1. Explicit follow-up turn OR blocking Stage 1/2 fundamental gap
        # ------------------------------------------------------------------
        open_follow_ups = memory.get_open_follow_ups()
        if follow_up_count > 0 and follow_up_count <= max_follow_ups and open_follow_ups:
            decision = self._plan_from_follow_up(
                blueprint=blueprint,
                memory=memory,
                opportunity=open_follow_ups[0],
                is_follow_up=True,
                has_uncovered_alternatives=has_uncovered_alternatives,
            )
            if decision is not None:
                return decision

        # Protect Hybrid Methodology: if Stage 1 or Stage 2 has a MISUNDERSTOOD concept
        # with < 2 explorations, revisit it before advancing into Stage 3/4 details.
        blocking_opp = self._find_blocking_foundation_gap(memory, open_follow_ups)
        if blocking_opp is not None:
            decision = self._plan_from_follow_up(
                blueprint=blueprint,
                memory=memory,
                opportunity=blocking_opp,
                is_follow_up=False,
                has_uncovered_alternatives=has_uncovered_alternatives,
                force_revisit_action=True,
            )
            if decision is not None:
                return decision

        # ------------------------------------------------------------------
        # 2. Initial Turn (Turn 0): Start at Stage 1 (or honor matching initial_topic)
        # ------------------------------------------------------------------
        if is_first_turn:
            initial_concept = self._select_initial_concept(blueprint, preferred_initial_topic)
            if initial_concept is not None:
                angle = self.diversity.select_best_angle(initial_concept, memory)
                objective = _build_objective(initial_concept, angle)
                assessment = self.diversity.assess_candidate(
                    initial_concept,
                    objective,
                    angle,
                    memory,
                    has_uncovered_alternatives=has_uncovered_alternatives,
                )
                topic = (
                    preferred_initial_topic.strip()
                    if preferred_initial_topic
                    and preferred_initial_topic.strip()
                    and blueprint.is_sparse_fallback
                    else initial_concept.name
                )
                return ProgressionDecision(
                    action="advance_concept",
                    stage=initial_concept.stage,
                    concept_id=initial_concept.concept_id,
                    concept_name=initial_concept.name,
                    topic=topic,
                    objective=objective,
                    angle=angle,
                    rag_query=_build_rag_query(initial_concept, angle, preferred_initial_topic),
                    target_modules=list(initial_concept.relevant_modules),
                    evidence_references=list(initial_concept.evidence_references),
                    is_follow_up=False,
                    rationale=(
                        f"Starting interview at {initial_concept.stage.display_title} with "
                        f"'{initial_concept.name}'."
                    ),
                    diversity_assessment=assessment,
                )

        # ------------------------------------------------------------------
        # 3. Hybrid Stage Progression (Stages 1 -> 2 -> 3 -> 4 -> 5)
        # ------------------------------------------------------------------
        current_stage = memory.state.current_stage
        start_idx = HYBRID_STAGE_ORDER.index(current_stage)

        for stage_idx in range(start_idx, len(HYBRID_STAGE_ORDER)):
            stage = HYBRID_STAGE_ORDER[stage_idx]

            # If current stage already met minimum coverage cleanly, advance to unvisited
            # core stages when turn budget needs breadth or no P1 concepts remain here.
            if stage == current_stage and stage != InterviewStage.ADAPTIVE_FOLLOW_UPS:
                stage_covered = memory.coverage.is_stage_sufficiently_covered(blueprint, stage)
                unvisited_later = [
                    s
                    for s in HYBRID_STAGE_ORDER[stage_idx + 1 :]
                    if s != InterviewStage.ADAPTIVE_FOLLOW_UPS
                    and blueprint.get_concepts_for_stage(s)
                    and all(
                        (r := memory.coverage.get_record(c.concept_id)) is None
                        or r.exploration_count == 0
                        for c in blueprint.get_concepts_for_stage(s)
                    )
                ]
                if stage_covered and unvisited_later:
                    remaining_turns = max(1, max_turns - turn_index)
                    has_p1_uncovered = any(
                        c.priority == 1
                        and (
                            (r := memory.coverage.get_record(c.concept_id)) is None
                            or r.status in (ConceptStatus.NOT_EXPLORED, ConceptStatus.INTRODUCED)
                        )
                        for c in blueprint.get_concepts_for_stage(stage)
                    )
                    if remaining_turns <= len(unvisited_later) + 1 or not has_p1_uncovered:
                        memory.mark_stage_completed(stage)
                        continue

            # In Stage 5, prioritize open follow-ups / unresolved gaps first
            if stage == InterviewStage.ADAPTIVE_FOLLOW_UPS and open_follow_ups:
                for opp in open_follow_ups:
                    fu_decision = self._plan_from_follow_up(
                        blueprint=blueprint,
                        memory=memory,
                        opportunity=opp,
                        is_follow_up=False,
                        has_uncovered_alternatives=has_uncovered_alternatives,
                    )
                    if fu_decision is not None:
                        return fu_decision

            candidate = self._pick_best_concept_in_stage(
                blueprint=blueprint,
                memory=memory,
                stage=stage,
                has_uncovered_alternatives=has_uncovered_alternatives,
            )
            if candidate is not None:
                concept, angle, objective, assessment = candidate
                is_transition = stage != current_stage
                if is_transition:
                    memory.mark_stage_completed(current_stage)
                return ProgressionDecision(
                    action="transition_stage" if is_transition else "advance_concept",
                    stage=stage,
                    concept_id=concept.concept_id,
                    concept_name=concept.name,
                    topic=concept.name,
                    objective=objective,
                    angle=angle,
                    rag_query=_build_rag_query(concept, angle),
                    target_modules=list(concept.relevant_modules),
                    evidence_references=list(concept.evidence_references),
                    is_follow_up=False,
                    revisit_reason=(assessment.reason if assessment.justified_revisit else None),
                    rationale=(
                        f"{'Transitioning to ' if is_transition else 'Continuing '}"
                        f"{stage.display_title}: "
                        f"investigating '{concept.name}' ({angle.label})."
                    ),
                    diversity_assessment=assessment,
                )

            # Current stage has no remaining actionable concepts -> mark completed if covered
            if memory.coverage.is_stage_sufficiently_covered(blueprint, stage):
                memory.mark_stage_completed(stage)

        # ------------------------------------------------------------------
        # 4. Revisit open follow-ups from earlier stages if main stages finished
        # ------------------------------------------------------------------
        if open_follow_ups:
            for opp in open_follow_ups:
                fu_decision = self._plan_from_follow_up(
                    blueprint=blueprint,
                    memory=memory,
                    opportunity=opp,
                    is_follow_up=False,
                    has_uncovered_alternatives=False,
                    force_revisit_action=True,
                )
                if fu_decision is not None:
                    return fu_decision

        # ------------------------------------------------------------------
        # 5. Exhausted coverage: pick highest-value concept with an unused angle
        # ------------------------------------------------------------------
        return self._plan_exhausted_fallback(blueprint, memory, turn_index, max_turns)

    def _select_initial_concept(
        self,
        blueprint: InterviewBlueprint,
        preferred_initial_topic: str | None,
    ) -> BlueprintConcept | None:
        s1_concepts = blueprint.get_concepts_for_stage(InterviewStage.PROJECT_UNDERSTANDING)
        if preferred_initial_topic and preferred_initial_topic.strip():
            pref = preferred_initial_topic.strip().lower()
            # Prefer a Stage 1 match first, then any explicit match in blueprint
            for c in s1_concepts:
                if pref in f"{c.name} {c.description}".lower():
                    return c
            for c in blueprint.concepts:
                if pref in f"{c.name} {c.description} {' '.join(c.relevant_modules)}".lower():
                    return c

        if s1_concepts:
            return s1_concepts[0]
        return blueprint.concepts[0] if blueprint.concepts else None

    def _find_blocking_foundation_gap(
        self,
        memory: ConversationMemoryController,
        open_follow_ups: list[FollowUpOpportunity],
    ) -> FollowUpOpportunity | None:
        """Identify unresolved Stage 1/2 misunderstandings that must precede deep code probes."""
        foundation_stages = (
            InterviewStage.PROJECT_UNDERSTANDING,
            InterviewStage.SYSTEM_ARCHITECTURE,
        )
        for opp in open_follow_ups:
            rec = memory.coverage.get_record(opp.concept_id)
            if (
                opp.stage in foundation_stages
                and rec is not None
                and rec.understanding_status == UnderstandingStatus.MISUNDERSTOOD
                and rec.exploration_count < 2
            ):
                return opp
        return None

    def _pick_best_concept_in_stage(
        self,
        blueprint: InterviewBlueprint,
        memory: ConversationMemoryController,
        stage: InterviewStage,
        has_uncovered_alternatives: bool,
    ) -> tuple[BlueprintConcept, InvestigationAngle, str, DiversityAssessment] | None:
        stage_concepts = blueprint.get_concepts_for_stage(stage)
        if not stage_concepts:
            return None

        # Partition into uncovered vs gap-needing concepts; respect dependencies first
        uncovered: list[BlueprintConcept] = []
        gaps: list[BlueprintConcept] = []
        for concept in stage_concepts:
            if concept.concept_id in memory.state.deferred_concepts:
                continue
            rec = memory.coverage.get_record(concept.concept_id)
            if rec is None or rec.status in (
                ConceptStatus.NOT_EXPLORED,
                ConceptStatus.INTRODUCED,
            ):
                uncovered.append(concept)
            elif rec.status in (
                ConceptStatus.REQUIRES_FOLLOW_UP,
                ConceptStatus.NEEDS_CLARIFICATION,
            ):
                gaps.append(concept)

        # Prefer dependency-ready uncovered concepts, then remaining uncovered, then gaps
        dep_ready = [c for c in uncovered if memory.coverage.dependencies_satisfied(c)]
        ordered_candidates = dep_ready + [c for c in uncovered if c not in dep_ready] + gaps

        for concept in ordered_candidates:
            rec = memory.coverage.get_record(concept.concept_id)
            is_gap = rec is not None and rec.status in (
                ConceptStatus.REQUIRES_FOLLOW_UP,
                ConceptStatus.NEEDS_CLARIFICATION,
            )
            has_contradiction = any(
                cr.concept_id == concept.concept_id for cr in memory.state.contradictions
            )
            angle = self.diversity.select_best_angle(
                concept,
                memory,
                has_contradiction=has_contradiction,
                has_gap=is_gap,
            )
            gap_reason = (
                rec.follow_up_opportunities[0]
                if (rec and rec.follow_up_opportunities)
                else (rec.unresolved_questions[0] if (rec and rec.unresolved_questions) else None)
            )
            if gap_reason:
                angle = _infer_angle_from_reason(gap_reason, angle)

            objective = _build_objective(concept, angle, gap_reason=gap_reason if is_gap else None)
            assessment = self.diversity.assess_candidate(
                concept=concept,
                objective=objective,
                angle=angle,
                memory=memory,
                has_uncovered_alternatives=has_uncovered_alternatives,
            )
            if assessment.allowed:
                return concept, angle, objective, assessment

        return None

    def _plan_from_follow_up(
        self,
        blueprint: InterviewBlueprint,
        memory: ConversationMemoryController,
        opportunity: FollowUpOpportunity,
        is_follow_up: bool,
        has_uncovered_alternatives: bool,
        force_revisit_action: bool = False,
    ) -> ProgressionDecision | None:
        concept = blueprint.get_concept(opportunity.concept_id)
        if concept is None:
            return None

        rec = memory.coverage.get_record(concept.concept_id)
        if rec is not None and rec.exploration_count >= 3:
            memory.defer_concept(
                concept.concept_id,
                reason="Max follow-up attempts reached; advancing to preserve breadth.",
            )
            return None

        try:
            default_angle = InvestigationAngle(opportunity.target_angle)
        except ValueError:
            default_angle = InvestigationAngle.GAP_CLARIFICATION

        angle = _infer_angle_from_reason(opportunity.reason, default_angle)
        if rec and angle.value in rec.angles_explored:
            # Pick a fresh non-repetitive angle while still addressing the gap
            angle = self.diversity.select_best_angle(
                concept,
                memory,
                has_contradiction="contradict" in opportunity.reason.lower(),
                has_gap=True,
            )

        objective = _build_objective(concept, angle, gap_reason=opportunity.reason)
        assessment = self.diversity.assess_candidate(
            concept=concept,
            objective=objective,
            angle=angle,
            memory=memory,
            has_uncovered_alternatives=has_uncovered_alternatives,
        )
        if not assessment.allowed:
            return None

        action: Literal["follow_up_gap", "revisit_earlier_stage"] = (
            "revisit_earlier_stage"
            if (force_revisit_action or concept.stage.order < memory.state.current_stage.order)
            else "follow_up_gap"
        )

        return ProgressionDecision(
            action=action,
            stage=concept.stage,
            concept_id=concept.concept_id,
            concept_name=concept.name,
            topic=concept.name,
            objective=objective,
            angle=angle,
            rag_query=_build_rag_query(concept, angle),
            target_modules=list(concept.relevant_modules),
            evidence_references=list(concept.evidence_references),
            is_follow_up=is_follow_up,
            revisit_reason=opportunity.reason,
            rationale=(
                f"Addressing unresolved gap on '{concept.name}' "
                f"({concept.stage.display_title}): {opportunity.reason}"
            ),
            diversity_assessment=assessment,
        )

    def _plan_exhausted_fallback(
        self,
        blueprint: InterviewBlueprint,
        memory: ConversationMemoryController,
        turn_index: int,
        max_turns: int,
    ) -> ProgressionDecision:
        """Select a fresh-angle synthesis probe when primary coverage is exhausted."""
        # Prefer partial/clarification concepts, then Stage 4/3/2 high-priority concepts
        ordered = sorted(
            blueprint.concepts,
            key=lambda c: (
                0
                if (
                    (rec := memory.coverage.get_record(c.concept_id)) is not None
                    and rec.understanding_status != UnderstandingStatus.CONFIDENT
                )
                else 1,
                c.priority,
                -c.stage.order,
            ),
        )

        turn_cursor = max(turn_index, len(memory.state.turns))
        if ordered:
            shift = turn_cursor % len(ordered)
            rotated = ordered[shift:] + ordered[:shift]
        else:
            rotated = []

        synthesis_lenses = (
            "cross-component coupling and data contracts",
            "failure recovery and graceful degradation",
            "scalability bottlenecks under concurrent load",
            "input validation and trust boundaries",
            "long-term maintainability and testing strategy",
        )
        lens = synthesis_lenses[turn_cursor % len(synthesis_lenses)]

        for concept in rotated:
            angle = self.diversity.select_best_angle(concept, memory)
            objective = _build_objective(
                concept,
                angle,
                gap_reason=(
                    f"Cross-cutting synthesis ({lens}) for turn {turn_index + 1}/{max_turns}"
                ),
            )
            assessment = self.diversity.assess_candidate(
                concept=concept,
                objective=objective,
                angle=angle,
                memory=memory,
                has_uncovered_alternatives=False,
            )
            if assessment.allowed:
                return ProgressionDecision(
                    action="exhausted_wrap_up",
                    stage=InterviewStage.ADAPTIVE_FOLLOW_UPS,
                    concept_id=concept.concept_id,
                    concept_name=concept.name,
                    topic=concept.name,
                    objective=objective,
                    angle=angle,
                    rag_query=_build_rag_query(concept, angle),
                    target_modules=list(concept.relevant_modules),
                    evidence_references=list(concept.evidence_references),
                    is_follow_up=False,
                    revisit_reason=(
                        "Primary blueprint coverage satisfied; exploring new perspective."
                    ),
                    rationale="All primary concepts explored; probing a fresh technical angle.",
                    diversity_assessment=assessment,
                )

        # Absolute final fallback if every concept & angle has been exhausted:
        # rotate across concepts and DEFAULT_ANGLE_ROTATION so objectives never repeat.
        anchor = (
            rotated[0]
            if rotated
            else BlueprintConcept(
                concept_id="stage5_synthesis",
                name="System Synthesis",
                stage=InterviewStage.ADAPTIVE_FOLLOW_UPS,
                description="Synthesize overall system design and architecture.",
            )
        )
        rotated_angle = DEFAULT_ANGLE_ROTATION[turn_cursor % len(DEFAULT_ANGLE_ROTATION)]
        return ProgressionDecision(
            action="exhausted_wrap_up",
            stage=InterviewStage.ADAPTIVE_FOLLOW_UPS,
            concept_id=anchor.concept_id,
            concept_name=anchor.name,
            topic=anchor.name,
            objective=(
                f"Synthesize {lens} for '{anchor.name}' in '{blueprint.project_name}' "
                f"(turn {turn_index + 1})."
            ),
            angle=rotated_angle,
            rag_query=_build_rag_query(anchor, rotated_angle),
            target_modules=list(anchor.relevant_modules),
            evidence_references=list(anchor.evidence_references),
            is_follow_up=False,
            revisit_reason=f"All planned concepts exhausted; rotating synthesis lens ({lens}).",
            rationale="Graceful non-repetitive wrap-up synthesis objective.",
            diversity_assessment=None,
        )
