"""Diversity and repetition control for adaptive interview investigation planning."""

import re
from enum import StrEnum

from pydantic import BaseModel, Field

from backend.app.intelligence.blueprint import BlueprintConcept
from backend.app.intelligence.coverage import ConceptStatus, UnderstandingStatus
from backend.app.intelligence.memory import ConversationMemoryController

_STOPWORDS: frozenset[str] = frozenset(
    {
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
        "its",
        "their",
        "about",
        "between",
        "behind",
        "explain",
        "describe",
        "investigate",
        "examine",
        "probe",
        "module",
        "component",
        "technology",
        "approach",
        "system",
        "can",
        "could",
        "would",
        "you",
        "your",
    }
)

_PHRASE_CANONICALS: tuple[tuple[str, str], ...] = (
    ("vector storage", "__tech_vector_store__"),
    ("vector store", "__tech_vector_store__"),
    ("vector database", "__tech_vector_store__"),
    ("semantic search", "__tech_vector_store__"),
    ("semantic retrieval", "__tech_vector_store__"),
    ("state machine", "__tech_orchestration__"),
    ("error handling", "__intent_error__"),
    ("failure recovery", "__intent_error__"),
    ("rate limit", "__intent_resilience__"),
    ("trade off", "__intent_tradeoffs__"),
    ("trade-off", "__intent_tradeoffs__"),
)

_TOKEN_CANONICALS: dict[str, str] = {
    # Decision / rationale intent verbs
    "rationale": "__intent_rationale__",
    "justify": "__intent_rationale__",
    "justifying": "__intent_rationale__",
    "reason": "__intent_rationale__",
    "reasons": "__intent_rationale__",
    "motivation": "__intent_rationale__",
    "selecting": "__intent_rationale__",
    "select": "__intent_rationale__",
    "selected": "__intent_rationale__",
    "choice": "__intent_rationale__",
    "choose": "__intent_rationale__",
    "choosing": "__intent_rationale__",
    "chosen": "__intent_rationale__",
    "decision": "__intent_rationale__",
    # Vector DB / ChromaDB
    "chromadb": "__tech_vector_store__",
    "chroma": "__tech_vector_store__",
    "vector_store": "__tech_vector_store__",
    "vector": "__tech_vector_store__",
    "vectors": "__tech_vector_store__",
    "embedding": "__tech_vector_store__",
    "embeddings": "__tech_vector_store__",
    # Persistence / SQLite
    "sqlite": "__tech_persistence__",
    "sqlite3": "__tech_persistence__",
    "sqlitesaver": "__tech_persistence__",
    "checkpointer": "__tech_persistence__",
    "checkpoint": "__tech_persistence__",
    "checkpoints": "__tech_persistence__",
    "persistence": "__tech_persistence__",
    "persist": "__tech_persistence__",
    # Orchestration / LangGraph
    "langgraph": "__tech_orchestration__",
    "orchestrator": "__tech_orchestration__",
    "orchestration": "__tech_orchestration__",
    "stategraph": "__tech_orchestration__",
    "workflow": "__tech_orchestration__",
    # Error handling
    "error": "__intent_error__",
    "errors": "__intent_error__",
    "exception": "__intent_error__",
    "exceptions": "__intent_error__",
    "failure": "__intent_error__",
    "failures": "__intent_error__",
    "fallback": "__intent_error__",
    "recovery": "__intent_error__",
    "resilience": "__intent_error__",
    # Concurrency
    "concurrency": "__intent_concurrency__",
    "concurrent": "__intent_concurrency__",
    "async": "__intent_concurrency__",
    "asynchronous": "__intent_concurrency__",
    "parallel": "__intent_concurrency__",
    "thread": "__intent_concurrency__",
    "race": "__intent_concurrency__",
    # Security
    "security": "__tech_auth__",
    "auth": "__tech_auth__",
    "authentication": "__tech_auth__",
    "authorization": "__tech_auth__",
    "jwt": "__tech_auth__",
    "token": "__tech_auth__",
    "tokens": "__tech_auth__",
}


class InvestigationAngle(StrEnum):
    """Distinct technical investigation perspectives for a concept or module."""

    PURPOSE_AND_VALUE = "purpose_and_value"
    ARCHITECTURE_OVERVIEW = "architecture_overview"
    DATA_FLOW = "data_flow"
    DESIGN_RATIONALE = "design_rationale"
    TRADE_OFFS_AND_LIMITATIONS = "trade_offs_and_limitations"
    IMPLEMENTATION_MECHANICS = "implementation_mechanics"
    ERROR_HANDLING = "error_handling"
    CONCURRENCY_AND_STATE = "concurrency_and_state"
    SECURITY_AND_BOUNDARIES = "security_and_boundaries"
    EDGE_CASES = "edge_cases"
    GAP_CLARIFICATION = "gap_clarification"
    CONTRADICTION_RESOLUTION = "contradiction_resolution"

    @property
    def label(self) -> str:
        """Human-readable label describing this technical perspective."""
        labels = {
            InvestigationAngle.PURPOSE_AND_VALUE: "Project Purpose & User Value",
            InvestigationAngle.ARCHITECTURE_OVERVIEW: "System Architecture & Responsibilities",
            InvestigationAngle.DATA_FLOW: "Data Flow & Component Handoffs",
            InvestigationAngle.DESIGN_RATIONALE: "Design Rationale & Pattern Selection",
            InvestigationAngle.TRADE_OFFS_AND_LIMITATIONS: "Engineering Trade-offs & Limitations",
            InvestigationAngle.IMPLEMENTATION_MECHANICS: (
                "Implementation Mechanics & Data Structures"
            ),
            InvestigationAngle.ERROR_HANDLING: "Error Handling & Failure Recovery",
            InvestigationAngle.CONCURRENCY_AND_STATE: "Concurrency, State & Performance",
            InvestigationAngle.SECURITY_AND_BOUNDARIES: "Security, Validation & Trust Boundaries",
            InvestigationAngle.EDGE_CASES: "Edge Cases & Boundary Conditions",
            InvestigationAngle.GAP_CLARIFICATION: "Knowledge Gap Clarification",
            InvestigationAngle.CONTRADICTION_RESOLUTION: "Contradiction & Evidence Verification",
        }
        return labels[self]


DEFAULT_ANGLE_ROTATION: tuple[InvestigationAngle, ...] = (
    InvestigationAngle.DESIGN_RATIONALE,
    InvestigationAngle.IMPLEMENTATION_MECHANICS,
    InvestigationAngle.ERROR_HANDLING,
    InvestigationAngle.CONCURRENCY_AND_STATE,
    InvestigationAngle.EDGE_CASES,
    InvestigationAngle.SECURITY_AND_BOUNDARIES,
    InvestigationAngle.TRADE_OFFS_AND_LIMITATIONS,
)


class DiversityAssessment(BaseModel):
    """Result of evaluating a proposed investigation step against conversation memory."""

    allowed: bool
    novelty_score: float = Field(..., ge=0.0, le=1.0)
    repetition_risk: float = Field(..., ge=0.0, le=1.0)
    justified_revisit: bool = False
    reason: str
    recommended_angle: InvestigationAngle


def _tokenize(text: str) -> set[str]:
    lowered = text.lower()
    for phrase, canonical in _PHRASE_CANONICALS:
        if phrase in lowered:
            lowered = lowered.replace(phrase, f" {canonical} ")
    raw_tokens = re.findall(r"[a-z0-9_]{3,}", lowered)
    normalized: set[str] = set()
    for tok in raw_tokens:
        if tok in _STOPWORDS:
            continue
        normalized.add(_TOKEN_CANONICALS.get(tok, tok))
    return normalized


def compute_objective_similarity(
    obj_a: str,
    obj_b: str,
    angle_a: InvestigationAngle | None = None,
    angle_b: InvestigationAngle | None = None,
) -> float:
    """Compute intent-aware similarity between two investigation objectives.

    Combines canonicalized token Jaccard similarity with optional InvestigationAngle
    alignment so semantically equivalent rephrasings with low lexical overlap are detected
    without requiring external embedding models or LLM calls.
    """
    tokens_a = _tokenize(obj_a)
    tokens_b = _tokenize(obj_b)
    if not tokens_a or not tokens_b:
        lexical_sim = 0.0
    else:
        intersection = tokens_a & tokens_b
        union = tokens_a | tokens_b
        lexical_sim = len(intersection) / len(union)

    if angle_a is not None and angle_b is not None and angle_a == angle_b:
        return round(min(1.0, max(lexical_sim, 0.35 + (0.65 * lexical_sim))), 3)
    return round(lexical_sim, 3)


class DiversityController:
    """Prevents repetitive questioning while permitting meaningful multi-angle module revisits."""

    OBJECTIVE_SIMILARITY_THRESHOLD = 0.65

    def select_best_angle(
        self,
        concept: BlueprintConcept,
        memory: ConversationMemoryController,
        has_contradiction: bool = False,
        has_gap: bool = False,
    ) -> InvestigationAngle:
        """Choose the highest-value non-repetitive angle for a concept."""
        record = memory.coverage.get_record(concept.concept_id)
        explored_angles = set(record.angles_explored) if record else set()

        if has_contradiction:
            if InvestigationAngle.CONTRADICTION_RESOLUTION.value not in explored_angles:
                return InvestigationAngle.CONTRADICTION_RESOLUTION
            if InvestigationAngle.GAP_CLARIFICATION.value not in explored_angles:
                return InvestigationAngle.GAP_CLARIFICATION

        if has_gap:
            if InvestigationAngle.GAP_CLARIFICATION.value not in explored_angles:
                return InvestigationAngle.GAP_CLARIFICATION

        # Prefer concept's declared angles that have not yet been explored
        for raw_angle in concept.investigation_angles:
            try:
                candidate = InvestigationAngle(raw_angle)
            except ValueError:
                continue
            if candidate.value not in explored_angles:
                return candidate

        # Fall back to global distinct angle rotation (allows revisiting a module from a new angle)
        for fallback_angle in DEFAULT_ANGLE_ROTATION:
            if fallback_angle.value not in explored_angles:
                return fallback_angle

        # If all angles explored, cycle based on exploration count
        idx = (record.exploration_count if record else 0) % len(DEFAULT_ANGLE_ROTATION)
        return DEFAULT_ANGLE_ROTATION[idx]

    def assess_candidate(
        self,
        concept: BlueprintConcept,
        objective: str,
        angle: InvestigationAngle,
        memory: ConversationMemoryController,
        has_uncovered_alternatives: bool = False,
    ) -> DiversityAssessment:
        """Assess whether investigating (concept, objective, angle) adds genuine value."""
        record = memory.coverage.get_record(concept.concept_id)
        prior_turns = [t for t in memory.state.turns if t.concept_id == concept.concept_id]
        prior_pairs: list[tuple[str, InvestigationAngle | None]] = []
        if record is not None:
            for prev_obj in record.objectives_attempted:
                if prev_obj:
                    prior_pairs.append((prev_obj, None))
        for prev_turn in prior_turns:
            if prev_turn.objective:
                try:
                    t_angle: InvestigationAngle | None = InvestigationAngle(prev_turn.angle)
                except ValueError:
                    t_angle = None
                prior_pairs.append((prev_turn.objective, t_angle))

        max_similarity = 0.0
        for prev_obj, prev_angle in prior_pairs:
            sim = compute_objective_similarity(
                objective,
                prev_obj,
                angle_a=angle,
                angle_b=prev_angle,
            )
            if sim > max_similarity:
                max_similarity = sim

        already_explored_concept = record is not None and record.exploration_count > 0
        angle_already_used = record is not None and angle.value in record.angles_explored

        has_unresolved_gap = False
        already_understood = False
        if record is not None:
            has_unresolved_gap = record.status in (
                ConceptStatus.REQUIRES_FOLLOW_UP,
                ConceptStatus.NEEDS_CLARIFICATION,
            ) or record.understanding_status in (
                UnderstandingStatus.MISUNDERSTOOD,
                UnderstandingStatus.PARTIAL,
            )
            already_understood = record.status == ConceptStatus.UNDERSTOOD

        open_follow_ups = [
            opp for opp in memory.get_open_follow_ups() if opp.concept_id == concept.concept_id
        ]
        if open_follow_ups:
            has_unresolved_gap = True

        # Check module overlap purely for diagnostic context (never blocks a new angle!)
        overlapping_modules = [
            mod for mod in concept.relevant_modules if mod in memory.state.investigated_modules
        ]

        # Case 1: Concept has never been explored
        if not already_explored_concept:
            return DiversityAssessment(
                allowed=True,
                novelty_score=1.0 if not overlapping_modules else 0.85,
                repetition_risk=0.0 if not overlapping_modules else 0.15,
                justified_revisit=bool(overlapping_modules),
                reason=(
                    f"First exploration of concept '{concept.concept_id}' "
                    f"using angle '{angle.value}'."
                ),
                recommended_angle=angle,
            )

        # Case 2: Concept already UNDERSTOOD and uncovered alternatives exist
        if already_understood and has_uncovered_alternatives and angle_already_used:
            alt_angle = self.select_best_angle(concept, memory)
            return DiversityAssessment(
                allowed=False,
                novelty_score=0.1,
                repetition_risk=0.9,
                justified_revisit=False,
                reason=(
                    f"Concept '{concept.concept_id}' is already UNDERSTOOD "
                    "and uncovered alternatives exist."
                ),
                recommended_angle=alt_angle,
            )

        # Case 3: Same angle + (semantically similar objective OR no gap when alternatives exist)
        is_gap_resolution_angle = angle in (
            InvestigationAngle.GAP_CLARIFICATION,
            InvestigationAngle.CONTRADICTION_RESOLUTION,
        )
        explored_set = set(record.angles_explored) if record else set()
        has_unused_angles = any(a.value not in explored_set for a in DEFAULT_ANGLE_ROTATION)
        redundant_same_angle = angle_already_used and (
            max_similarity >= self.OBJECTIVE_SIMILARITY_THRESHOLD
            or (not has_unresolved_gap and (has_uncovered_alternatives or has_unused_angles))
        )
        if redundant_same_angle and not (
            has_unresolved_gap and is_gap_resolution_angle and max_similarity < 0.9
        ):
            alt_angle = self.select_best_angle(
                concept,
                memory,
                has_contradiction=bool(memory.state.contradictions),
                has_gap=has_unresolved_gap,
            )
            return DiversityAssessment(
                allowed=False,
                novelty_score=round(max(0.0, 1.0 - max_similarity), 3),
                repetition_risk=round(max(0.75, max_similarity), 3),
                justified_revisit=False,
                reason=(
                    f"Duplicate intent/angle '{angle.value}' (similarity={max_similarity:.2f}) "
                    f"already explored for '{concept.concept_id}'."
                ),
                recommended_angle=alt_angle,
            )

        # Case 4: Meaningful revisit — distinct angle or genuine gap resolution
        if not angle_already_used:
            novelty = round(max(0.55, 1.0 - (0.4 * max_similarity)), 3)
            return DiversityAssessment(
                allowed=True,
                novelty_score=novelty,
                repetition_risk=round(1.0 - novelty, 3),
                justified_revisit=True,
                reason=(
                    f"Justified revisit of '{concept.concept_id}' "
                    f"from fresh perspective '{angle.value}'."
                ),
                recommended_angle=angle,
            )

        if has_unresolved_gap:
            novelty = round(max(0.5, 1.0 - (0.5 * max_similarity)), 3)
            return DiversityAssessment(
                allowed=True,
                novelty_score=novelty,
                repetition_risk=round(1.0 - novelty, 3),
                justified_revisit=True,
                reason=(
                    f"Justified revisit of '{concept.concept_id}' to resolve open knowledge gap."
                ),
                recommended_angle=angle,
            )

        # Default: allowed only if no uncovered alternatives exist and similarity is low
        allowed = (
            not has_uncovered_alternatives and max_similarity < self.OBJECTIVE_SIMILARITY_THRESHOLD
        )
        return DiversityAssessment(
            allowed=allowed,
            novelty_score=round(max(0.2, 1.0 - max_similarity), 3),
            repetition_risk=round(min(0.85, max_similarity + 0.2), 3),
            justified_revisit=allowed,
            reason=(
                "No uncovered alternatives remain; probing with modified objective."
                if allowed
                else f"Prefer uncovered concepts over repeating '{concept.concept_id}'."
            ),
            recommended_angle=angle,
        )
