"""Substantive concept coverage tracking across interview stages and turns."""

import re
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.app.intelligence.blueprint import (
    BlueprintConcept,
    InterviewBlueprint,
    InterviewStage,
)

_NON_SUBSTANTIVE_FILLER: frozenset[str] = frozenset(
    {
        "yes",
        "no",
        "ok",
        "okay",
        "idk",
        "dont",
        "don",
        "know",
        "none",
        "na",
        "maybe",
        "sure",
        "unsure",
        "pass",
        "skip",
    }
)

_MOTIVATION_PATTERNS: tuple[str, ...] = (
    "because",
    "in order to",
    "so that",
    "to avoid",
    "to prevent",
    "chosen for",
    "selected for",
    "rationale",
    "trade-off",
    "tradeoff",
)


class ConceptStatus(StrEnum):
    """Investigation coverage state for a blueprint concept."""

    NOT_EXPLORED = "NOT_EXPLORED"
    INTRODUCED = "INTRODUCED"
    EXPLORED = "EXPLORED"
    UNDERSTOOD = "UNDERSTOOD"
    NEEDS_CLARIFICATION = "NEEDS_CLARIFICATION"
    REQUIRES_FOLLOW_UP = "REQUIRES_FOLLOW_UP"


class UnderstandingStatus(StrEnum):
    """Substantive candidate comprehension level for a concept."""

    UNTESTED = "UNTESTED"
    CONFIDENT = "CONFIDENT"
    CONCEPTUAL_ONLY = "CONCEPTUAL_ONLY"
    PARTIAL = "PARTIAL"
    MISUNDERSTOOD = "MISUNDERSTOOD"


GroundingAssessment = Literal[
    "untested",
    "grounded",
    "documented",
    "unverified_insufficient_evidence",
    "unsupported_claims",
    "contradicted",
]


def is_substantive_answer(candidate_answer: str | None) -> bool:
    """Return True if candidate_answer contains non-trivial technical content.

    Avoids arbitrary character-length cutoffs that would penalize concise, accurate
    explanations (e.g., 'Uses SqliteSaver WAL') while rejecting vacuous responses
    like 'yes', 'idk', or 'I don't know'.
    """
    cleaned = (candidate_answer or "").strip()
    if not cleaned:
        return False

    tokens = re.findall(r"[a-zA-Z0-9_]{2,}", cleaned.lower())
    meaningful = [t for t in tokens if t not in _NON_SUBSTANTIVE_FILLER]
    if len(meaningful) >= 2:
        return True
    if len(meaningful) == 1 and len(meaningful[0]) >= 8:
        return True
    return False


def _extract_reported_motivations(candidate_answer: str | None) -> list[str]:
    """Extract candidate-reported design motivations without treating them as verified facts."""
    cleaned = (candidate_answer or "").strip()
    if not cleaned:
        return []
    lower = cleaned.lower()
    if not any(pat in lower for pat in _MOTIVATION_PATTERNS):
        return []
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    return [
        f"Candidate-reported motivation: {sent}"
        for sent in sentences
        if any(pat in sent.lower() for pat in _MOTIVATION_PATTERNS)
    ][:3]


class ConceptCoverageRecord(BaseModel):
    """Per-concept coverage, exploration count, and comprehension tracking."""

    concept_id: str
    concept_name: str
    stage: InterviewStage
    associated_modules: list[str] = Field(default_factory=list)
    evidence_references: list[str] = Field(default_factory=list)
    status: ConceptStatus = Field(default=ConceptStatus.NOT_EXPLORED)
    exploration_count: int = Field(
        default=0,
        ge=0,
        description="Number of substantive Q&A explorations completed for this concept",
    )
    understanding_status: UnderstandingStatus = Field(default=UnderstandingStatus.UNTESTED)
    conceptual_understanding: bool = Field(
        default=False,
        description="Whether candidate demonstrated sound conceptual/architectural reasoning",
    )
    repo_grounded: bool = Field(
        default=False,
        description="Whether claims were explicitly grounded against repository evidence",
    )
    grounding_assessment: GroundingAssessment = Field(
        default="untested",
        description=(
            "Distinguishes grounded vs insufficient evidence vs unsupported vs contradicted"
        ),
    )
    reported_motivations: list[str] = Field(
        default_factory=list,
        description="Design motivations asserted by candidate (not automatically verified facts)",
    )
    unsupported_claims_count: int = Field(default=0, ge=0)
    contradictions_count: int = Field(default=0, ge=0)
    angles_explored: list[str] = Field(default_factory=list)
    objectives_attempted: list[str] = Field(default_factory=list)
    unresolved_questions: list[str] = Field(default_factory=list)
    follow_up_opportunities: list[str] = Field(default_factory=list)
    last_score: float | None = Field(default=None)
    evidence_grounded_count: int = Field(default=0, ge=0)


class ConceptCoverageTracker:
    """Tracks investigation depth, status, and understanding gaps per blueprint concept."""

    UNDERSTOOD_SCORE_THRESHOLD = 7.5
    GROUNDING_SCORE_THRESHOLD = 6.5
    CLARIFICATION_SCORE_THRESHOLD = 6.5
    MISUNDERSTOOD_SCORE_THRESHOLD = 4.5

    def __init__(self, records: dict[str, ConceptCoverageRecord] | None = None) -> None:
        self._records: dict[str, ConceptCoverageRecord] = dict(records or {})

    @classmethod
    def from_blueprint(cls, blueprint: InterviewBlueprint) -> "ConceptCoverageTracker":
        """Initialize coverage records for every concept in an InterviewBlueprint."""
        records: dict[str, ConceptCoverageRecord] = {}
        for concept in blueprint.concepts:
            records[concept.concept_id] = ConceptCoverageRecord(
                concept_id=concept.concept_id,
                concept_name=concept.name,
                stage=concept.stage,
                associated_modules=list(concept.relevant_modules),
                evidence_references=list(concept.evidence_references),
            )
        return cls(records=records)

    @property
    def records(self) -> dict[str, ConceptCoverageRecord]:
        """Return mapping of concept_id to ConceptCoverageRecord."""
        return self._records

    def get_record(self, concept_id: str) -> ConceptCoverageRecord | None:
        """Retrieve coverage record for a specific concept_id."""
        return self._records.get(concept_id)

    def ensure_concept(
        self,
        concept_id: str,
        concept_name: str | None = None,
        stage: InterviewStage = InterviewStage.SYSTEM_ARCHITECTURE,
        associated_modules: list[str] | None = None,
        evidence_references: list[str] | None = None,
    ) -> ConceptCoverageRecord:
        """Return existing record or register an ad-hoc concept safely."""
        if concept_id in self._records:
            return self._records[concept_id]
        record = ConceptCoverageRecord(
            concept_id=concept_id,
            concept_name=concept_name or concept_id,
            stage=stage,
            associated_modules=list(associated_modules or []),
            evidence_references=list(evidence_references or []),
        )
        self._records[concept_id] = record
        return record

    def mark_introduced(
        self,
        concept_id: str,
        angle: str | None = None,
        objective: str | None = None,
    ) -> ConceptCoverageRecord | None:
        """Mark a concept as introduced when a question is planned/asked.

        Mentioning or introducing a concept never marks it UNDERSTOOD.
        """
        record = self._records.get(concept_id)
        if record is None:
            return None

        angles = list(record.angles_explored)
        if angle and angle not in angles:
            angles.append(angle)

        objectives = list(record.objectives_attempted)
        if objective and objective not in objectives:
            objectives.append(objective)

        new_status = (
            ConceptStatus.INTRODUCED
            if record.status == ConceptStatus.NOT_EXPLORED
            else record.status
        )
        updated = record.model_copy(
            update={
                "status": new_status,
                "angles_explored": angles,
                "objectives_attempted": objectives,
            }
        )
        self._records[concept_id] = updated
        return updated

    def record_exploration(
        self,
        concept_id: str,
        evaluation_data: dict[str, Any] | None = None,
        candidate_answer: str | None = None,
        angle: str | None = None,
        objective: str | None = None,
    ) -> ConceptCoverageRecord:
        """Update concept coverage based on substantive answer evaluation and evidence grounding.

        High evaluation scores alone never establish repository-specific factual grounding.
        Insufficient repository evidence does not mark a candidate as contradicted/incorrect.
        """
        record = self.ensure_concept(concept_id)
        eval_dict = evaluation_data or {}

        score_raw = eval_dict.get("overall_score")
        if score_raw is None:
            score_raw = eval_dict.get("overall_turn_score")
        score = float(score_raw) if isinstance(score_raw, (int, float)) else 0.0

        grounding_raw = eval_dict.get("codebase_grounding")
        if grounding_raw is None:
            grounding_raw = eval_dict.get("grounding_score")
        grounding_score = float(grounding_raw) if isinstance(grounding_raw, (int, float)) else None

        correctness = bool(eval_dict.get("correctness", score >= 5.0))
        should_follow_up = bool(eval_dict.get("should_follow_up", False))
        discrepancies = eval_dict.get("discrepancies") or []
        verifications = eval_dict.get("verifications") or []
        weaknesses = [str(w).strip() for w in (eval_dict.get("weaknesses") or []) if str(w).strip()]
        grounded_flag = bool(eval_dict.get("grounded_in_evidence", True))

        contradicted_verifs = [
            v
            for v in verifications
            if isinstance(v, dict) and str(v.get("verdict", "")).lower() == "contradicted"
        ]
        unverified_verifs = [
            v
            for v in verifications
            if isinstance(v, dict)
            and str(v.get("verdict", "")).lower() == "unverified_insufficient_evidence"
        ]
        supported_verifs = [
            v
            for v in verifications
            if isinstance(v, dict) and str(v.get("verdict", "")).lower() == "supported"
        ]
        doc_supported_verifs = [
            v for v in supported_verifs if str(v.get("evidence_basis", "")).lower() == "documented"
        ]
        impl_supported_verifs = [
            v for v in supported_verifs if str(v.get("evidence_basis", "")).lower() != "documented"
        ]
        general_verifs = [
            v
            for v in verifications
            if isinstance(v, dict) and str(v.get("verdict", "")).lower() == "general_knowledge"
        ]

        has_contradiction = bool(discrepancies) or bool(contradicted_verifs)
        has_unverified = bool(unverified_verifs)
        substantive_answer = is_substantive_answer(candidate_answer)

        # Explicit repository grounding requires executable code corroboration
        # (never documentation or score alone)
        if verifications:
            explicit_repo_grounded = (
                not has_contradiction
                and not has_unverified
                and bool(impl_supported_verifs)
                and grounded_flag
                and (grounding_score is None or grounding_score >= self.GROUNDING_SCORE_THRESHOLD)
            )
        else:
            explicit_repo_grounded = (
                not has_contradiction
                and grounded_flag
                and (grounding_score is None or grounding_score >= self.GROUNDING_SCORE_THRESHOLD)
            )

        conceptual_sound = (
            substantive_answer
            and not has_contradiction
            and correctness
            and score >= self.CLARIFICATION_SCORE_THRESHOLD
        )

        angles = list(record.angles_explored)
        if angle and angle not in angles:
            angles.append(angle)

        objectives = list(record.objectives_attempted)
        if objective and objective not in objectives:
            objectives.append(objective)

        motivations = list(record.reported_motivations)
        for mot in _extract_reported_motivations(candidate_answer):
            if mot not in motivations:
                motivations.append(mot)

        unresolved = list(record.unresolved_questions)
        follow_ups = list(record.follow_up_opportunities)

        for disc in discrepancies:
            if isinstance(disc, dict):
                claimed = str(disc.get("claimed_assertion") or "").strip()
                explanation = str(disc.get("explanation") or "").strip()
                msg = (
                    f"Resolve contradiction: '{claimed}' ({explanation})"
                    if claimed
                    else explanation
                )
                if msg and msg not in follow_ups:
                    follow_ups.append(msg)
                if explanation and explanation not in unresolved:
                    unresolved.append(explanation)

        for uv in unverified_verifs:
            reasoning = str(uv.get("reasoning") or "").strip()
            if reasoning and reasoning not in unresolved:
                unresolved.append(reasoning)

        for weak in weaknesses:
            if weak not in unresolved:
                unresolved.append(weak)
            if should_follow_up and weak not in follow_ups:
                follow_ups.append(weak)

        # Classification preserving conceptual vs repo-grounded vs insufficient-evidence semantics
        grounding_assessment: GroundingAssessment
        if has_contradiction:
            grounding_assessment = "contradicted"
            understanding = UnderstandingStatus.MISUNDERSTOOD
            status = (
                ConceptStatus.REQUIRES_FOLLOW_UP
                if (should_follow_up or has_contradiction)
                else ConceptStatus.NEEDS_CLARIFICATION
            )
            repo_grounded = False
        elif (
            not substantive_answer or not correctness or score < self.MISUNDERSTOOD_SCORE_THRESHOLD
        ):
            # If answer wasn't contradicted and only lacked repo evidence, don't label MISUNDERSTOOD
            if has_unverified and not weaknesses and score >= self.MISUNDERSTOOD_SCORE_THRESHOLD:
                grounding_assessment = "unverified_insufficient_evidence"
                understanding = UnderstandingStatus.PARTIAL
                status = ConceptStatus.NEEDS_CLARIFICATION
            else:
                grounding_assessment = "unsupported_claims" if has_unverified else "untested"
                understanding = (
                    UnderstandingStatus.MISUNDERSTOOD
                    if (not substantive_answer or score < self.MISUNDERSTOOD_SCORE_THRESHOLD)
                    else UnderstandingStatus.PARTIAL
                )
                status = (
                    ConceptStatus.REQUIRES_FOLLOW_UP
                    if should_follow_up
                    else ConceptStatus.NEEDS_CLARIFICATION
                )
            repo_grounded = False
        elif (
            substantive_answer
            and score >= self.UNDERSTOOD_SCORE_THRESHOLD
            and correctness
            and not should_follow_up
            and explicit_repo_grounded
        ):
            grounding_assessment = "grounded"
            understanding = UnderstandingStatus.CONFIDENT
            status = ConceptStatus.UNDERSTOOD
            repo_grounded = True
            follow_ups = []
            unresolved = []
        elif not explicit_repo_grounded:
            # Conceptual, documented, or unverified answer without executable code verification
            if doc_supported_verifs and not has_unverified:
                grounding_assessment = "documented"
            elif has_unverified or (general_verifs and not supported_verifs) or not grounded_flag:
                grounding_assessment = (
                    "unverified_insufficient_evidence"
                    if (has_unverified or not grounded_flag)
                    else "unsupported_claims"
                )
            else:
                grounding_assessment = "unsupported_claims"

            repo_grounded = False
            if score >= self.UNDERSTOOD_SCORE_THRESHOLD and correctness:
                understanding = UnderstandingStatus.CONCEPTUAL_ONLY
                # Documented conceptual answers without weaknesses are cleanly EXPLORED
                # (preserving conceptual vs code-ownership without bogus follow-up loops)
                if (
                    doc_supported_verifs
                    and not weaknesses
                    and not should_follow_up
                    and not has_unverified
                ):
                    status = ConceptStatus.EXPLORED
                else:
                    status = (
                        ConceptStatus.REQUIRES_FOLLOW_UP
                        if should_follow_up
                        else ConceptStatus.NEEDS_CLARIFICATION
                    )
            else:
                understanding = UnderstandingStatus.PARTIAL
                status = (
                    ConceptStatus.REQUIRES_FOLLOW_UP
                    if should_follow_up
                    else (
                        ConceptStatus.NEEDS_CLARIFICATION
                        if (weaknesses or has_unverified)
                        else ConceptStatus.EXPLORED
                    )
                )
        else:
            grounding_assessment = "grounded" if explicit_repo_grounded else "unsupported_claims"
            repo_grounded = explicit_repo_grounded
            understanding = UnderstandingStatus.PARTIAL
            if should_follow_up:
                status = ConceptStatus.REQUIRES_FOLLOW_UP
            elif weaknesses or score < self.CLARIFICATION_SCORE_THRESHOLD:
                status = ConceptStatus.NEEDS_CLARIFICATION
            else:
                status = ConceptStatus.EXPLORED

        grounded_inc = 1 if repo_grounded else 0

        updated = record.model_copy(
            update={
                "status": status,
                "exploration_count": record.exploration_count + 1,
                "understanding_status": understanding,
                "conceptual_understanding": conceptual_sound,
                "repo_grounded": repo_grounded,
                "grounding_assessment": grounding_assessment,
                "reported_motivations": motivations,
                "unsupported_claims_count": (
                    record.unsupported_claims_count + len(unverified_verifs)
                ),
                "contradictions_count": record.contradictions_count
                + max(len(discrepancies), len(contradicted_verifs)),
                "angles_explored": angles,
                "objectives_attempted": objectives,
                "unresolved_questions": unresolved,
                "follow_up_opportunities": follow_ups,
                "last_score": score,
                "evidence_grounded_count": record.evidence_grounded_count + grounded_inc,
            }
        )
        self._records[concept_id] = updated
        return updated

    def get_concepts_by_status(self, *statuses: ConceptStatus) -> list[ConceptCoverageRecord]:
        """Return coverage records matching any of the supplied ConceptStatus values."""
        allowed = set(statuses)
        return [r for r in self._records.values() if r.status in allowed]

    def get_uncovered_concept_ids(self, stage: InterviewStage | None = None) -> list[str]:
        """Return concept_ids that are NOT_EXPLORED or only INTRODUCED."""
        uncovered_states = {ConceptStatus.NOT_EXPLORED, ConceptStatus.INTRODUCED}
        return [
            cid
            for cid, rec in self._records.items()
            if rec.status in uncovered_states and (stage is None or rec.stage == stage)
        ]

    def get_gap_concept_ids(self) -> list[str]:
        """Return concept_ids needing follow-up or clarification."""
        gap_states = {ConceptStatus.REQUIRES_FOLLOW_UP, ConceptStatus.NEEDS_CLARIFICATION}
        return [cid for cid, rec in self._records.items() if rec.status in gap_states]

    def is_stage_sufficiently_covered(
        self,
        blueprint: InterviewBlueprint,
        stage: InterviewStage,
    ) -> bool:
        """Check whether the stage meets minimum coverage and has no blocking critical gaps."""
        stage_bp = blueprint.get_stage_blueprint(stage)
        stage_records = [r for r in self._records.values() if r.stage == stage]
        if not stage_records:
            return True

        min_required = stage_bp.minimum_concepts_to_cover if stage_bp else 1
        explored_states = {
            ConceptStatus.EXPLORED,
            ConceptStatus.UNDERSTOOD,
            ConceptStatus.NEEDS_CLARIFICATION,
            ConceptStatus.REQUIRES_FOLLOW_UP,
        }
        explored_count = sum(1 for r in stage_records if r.status in explored_states)
        if explored_count < min(min_required, len(stage_records)):
            return False

        # If Stage 1 or Stage 2 has an unresolved MISUNDERSTOOD concept, stage is not yet solid
        if stage in (InterviewStage.PROJECT_UNDERSTANDING, InterviewStage.SYSTEM_ARCHITECTURE):
            has_blocking_gap = any(
                r.understanding_status == UnderstandingStatus.MISUNDERSTOOD
                and r.exploration_count < 2
                for r in stage_records
            )
            if has_blocking_gap:
                return False

        return True

    def dependencies_satisfied(self, concept: BlueprintConcept) -> bool:
        """Return True if all prerequisite concepts have been explored at least once."""
        for dep_id in concept.dependencies:
            rec = self._records.get(dep_id)
            if rec is not None and rec.status in (
                ConceptStatus.NOT_EXPLORED,
                ConceptStatus.INTRODUCED,
            ):
                return False
        return True

    def to_dict(self) -> dict[str, Any]:
        """Serialize tracker records to a JSON-compatible dictionary."""
        return {cid: rec.model_dump(mode="json") for cid, rec in self._records.items()}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ConceptCoverageTracker":
        """Restore ConceptCoverageTracker from serialized dictionary."""
        records: dict[str, ConceptCoverageRecord] = {}
        for cid, raw in data.items():
            if isinstance(raw, ConceptCoverageRecord):
                records[cid] = raw
            elif isinstance(raw, dict):
                records[cid] = ConceptCoverageRecord.model_validate(raw)
        return cls(records=records)
