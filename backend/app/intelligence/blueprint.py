"""Adaptive Interview Blueprint Generator grounded in RepositoryKnowledgeProfile."""

import hashlib
import re
from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

from backend.app.intelligence.models import (
    DataFlowSummary,
    DecisionSummary,
    ModuleSummary,
    RepositoryKnowledgeProfile,
)


class InterviewStage(StrEnum):
    """Mandatory 5-stage Hybrid Interview Methodology progression."""

    PROJECT_UNDERSTANDING = "stage_1_project_understanding"
    SYSTEM_ARCHITECTURE = "stage_2_system_architecture"
    ENGINEERING_DECISIONS = "stage_3_engineering_decisions"
    IMPLEMENTATION_INVESTIGATION = "stage_4_implementation_investigation"
    ADAPTIVE_FOLLOW_UPS = "stage_5_adaptive_follow_ups"

    @property
    def order(self) -> int:
        """Numeric 1-based stage order in the Hybrid methodology."""
        order_map = {
            InterviewStage.PROJECT_UNDERSTANDING: 1,
            InterviewStage.SYSTEM_ARCHITECTURE: 2,
            InterviewStage.ENGINEERING_DECISIONS: 3,
            InterviewStage.IMPLEMENTATION_INVESTIGATION: 4,
            InterviewStage.ADAPTIVE_FOLLOW_UPS: 5,
        }
        return order_map[self]

    @property
    def display_title(self) -> str:
        """Human-readable title for the interview stage."""
        title_map = {
            InterviewStage.PROJECT_UNDERSTANDING: "Stage 1 — Project Understanding",
            InterviewStage.SYSTEM_ARCHITECTURE: "Stage 2 — System Architecture",
            InterviewStage.ENGINEERING_DECISIONS: "Stage 3 — Engineering Decisions",
            InterviewStage.IMPLEMENTATION_INVESTIGATION: "Stage 4 — Implementation Investigation",
            InterviewStage.ADAPTIVE_FOLLOW_UPS: "Stage 5 — Adaptive Follow-ups",
        }
        return title_map[self]


HYBRID_STAGE_ORDER: tuple[InterviewStage, ...] = (
    InterviewStage.PROJECT_UNDERSTANDING,
    InterviewStage.SYSTEM_ARCHITECTURE,
    InterviewStage.ENGINEERING_DECISIONS,
    InterviewStage.IMPLEMENTATION_INVESTIGATION,
    InterviewStage.ADAPTIVE_FOLLOW_UPS,
)


class BlueprintConcept(BaseModel):
    """A structured, evidence-grounded concept to investigate during the interview."""

    concept_id: str = Field(..., min_length=1, description="Deterministic concept identifier")
    name: str = Field(..., min_length=1, description="Concise technical topic or concept name")
    stage: InterviewStage = Field(..., description="Hybrid methodology stage owning this concept")
    description: str = Field(
        ..., description="What should be investigated and why it matters for this repository"
    )
    priority: int = Field(
        default=2,
        ge=1,
        le=3,
        description="Investigation priority: 1 (highest), 2 (core), 3 (supplementary)",
    )
    relevant_modules: list[str] = Field(
        default_factory=list,
        description="Repository file paths associated with this concept",
    )
    evidence_references: list[str] = Field(
        default_factory=list,
        description="Verifiable file citations, symbols, or facts backing this concept",
    )
    dependencies: list[str] = Field(
        default_factory=list,
        description="Prerequisite concept_ids that ideally precede this concept",
    )
    suggested_order: int = Field(
        default=1, ge=1, description="Recommended 1-based position in the interview order"
    )
    expected_understanding: list[str] = Field(
        default_factory=list,
        description="Substantive understanding objectives the candidate should demonstrate",
    )
    potential_follow_ups: list[str] = Field(
        default_factory=list,
        description="Targeted follow-up directions if answers are partial or inconsistent",
    )
    investigation_angles: list[str] = Field(
        default_factory=list,
        description="Distinct technical perspectives available for investigating this concept",
    )
    grounding_status: Literal["verified", "inferred", "sparse"] = Field(
        default="verified",
        description="Epistemic grounding status based on repository profile evidence",
    )


class StageBlueprint(BaseModel):
    """Blueprint metadata and coverage targets for a single Hybrid interview stage."""

    stage: InterviewStage
    title: str
    order: int = Field(..., ge=1, le=5)
    objectives: list[str] = Field(default_factory=list)
    concept_ids: list[str] = Field(default_factory=list)
    minimum_concepts_to_cover: int = Field(default=1, ge=0)
    completion_criteria: str = Field(default="")


class InterviewBlueprint(BaseModel):
    """Strategic, repository-specific interview plan generated from a knowledge profile.

    An InterviewBlueprint defines *what* to investigate, *why* it matters, and *which*
    repository evidence supports each concept—never a generic pre-baked question script.
    """

    blueprint_id: str = Field(..., min_length=1)
    repo_id: str = Field(..., min_length=1)
    content_hash: str = Field(..., min_length=1)
    project_name: str = Field(..., min_length=1)
    purpose: str = Field(default="")
    problem_statement: str = Field(default="")
    interview_type: str = Field(default="system_design")
    difficulty: str = Field(default="medium")
    interview_objectives: list[str] = Field(default_factory=list)
    stages: list[StageBlueprint] = Field(default_factory=list)
    concepts: list[BlueprintConcept] = Field(default_factory=list)
    suggested_investigation_order: list[str] = Field(default_factory=list)
    coverage_requirements: dict[str, int] = Field(
        default_factory=dict,
        description="Minimum concept count expected per stage value",
    )
    verified_facts: list[str] = Field(default_factory=list)
    reasonable_inferences: list[str] = Field(default_factory=list)
    known_limitations: list[str] = Field(default_factory=list)
    unknown_areas: list[str] = Field(default_factory=list)
    is_sparse_fallback: bool = Field(default=False)
    generated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())

    def get_concept(self, concept_id: str) -> BlueprintConcept | None:
        """Return the BlueprintConcept matching concept_id, or None."""
        for concept in self.concepts:
            if concept.concept_id == concept_id:
                return concept
        return None

    def get_concepts_for_stage(self, stage: InterviewStage) -> list[BlueprintConcept]:
        """Return all concepts assigned to the given Hybrid stage, sorted by priority and order."""
        matching = [c for c in self.concepts if c.stage == stage]
        return sorted(matching, key=lambda c: (c.priority, c.suggested_order))

    def get_stage_blueprint(self, stage: InterviewStage) -> StageBlueprint | None:
        """Return the StageBlueprint metadata for the given stage."""
        for stage_bp in self.stages:
            if stage_bp.stage == stage:
                return stage_bp
        return None


def _slugify(text: str, max_len: int = 36) -> str:
    """Create a deterministic lowercase identifier slug."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    if not cleaned:
        return "concept"
    return cleaned[:max_len].rstrip("_") or "concept"


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    """Deduplicate non-empty strings while preserving original order."""
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        stripped = item.strip()
        if stripped and stripped not in seen:
            seen.add(stripped)
            result.append(stripped)
    return result


def _match_evidence_for_terms(
    terms: list[str],
    evidence_pool: list[str],
    verified_facts: list[str],
) -> list[str]:
    """Select evidence references and verified facts relevant to the supplied terms."""
    lowered_terms = [t.lower() for t in terms if t and len(t.strip()) >= 3]
    if not lowered_terms:
        return []

    matched: list[str] = []
    for item in [*evidence_pool, *verified_facts]:
        item_lower = item.lower()
        if any(term in item_lower for term in lowered_terms):
            matched.append(item)
    return _dedupe_preserve_order(matched)


def _match_modules_for_text(
    text: str,
    modules: list[ModuleSummary],
) -> list[str]:
    """Identify repository module paths referenced or semantically linked to text."""
    lowered = text.lower()
    matched_paths: list[str] = []
    for mod in modules:
        file_lower = mod.file_path.lower()
        stem = file_lower.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        tokens = [file_lower, stem] + [sym.lower() for sym in mod.key_symbols if len(sym) >= 3]
        purpose_words = [
            w
            for w in re.findall(r"[a-z0-9_]{4,}", mod.purpose.lower())
            if w not in {"this", "with"}
        ]
        if (
            any(tok in lowered for tok in tokens)
            or sum(1 for w in purpose_words if w in lowered) >= 2
        ):
            matched_paths.append(mod.file_path)
    return _dedupe_preserve_order(matched_paths)


def _build_component_relationships(modules: list[ModuleSummary]) -> list[str]:
    """Derive verified component relationship summaries from module dependency metadata."""
    relationships: list[str] = []
    module_stems: dict[str, str] = {}
    for mod in modules:
        stem = mod.file_path.rsplit("/", 1)[-1].rsplit(".", 1)[0].lower()
        module_stems[stem] = mod.file_path

    for mod in modules:
        linked: list[str] = []
        for dep in mod.dependencies:
            dep_lower = dep.lower()
            for stem, target_path in module_stems.items():
                if target_path != mod.file_path and (
                    stem in dep_lower or target_path.lower() in dep_lower
                ):
                    linked.append(target_path)
        if linked:
            relationships.append(
                f"{mod.file_path} interacts with {', '.join(_dedupe_preserve_order(linked))}"
            )
    return relationships


class InterviewBlueprintGenerator:
    """Deterministic generator converting RepositoryKnowledgeProfile into an InterviewBlueprint.

    Preserves strict epistemic grounding (verified facts vs inferences vs unknowns)
    and never invokes external LLMs or invents undocumented repository claims.
    """

    def generate_from_profile(
        self,
        profile: RepositoryKnowledgeProfile,
        interview_type: str = "system_design",
        difficulty: str = "medium",
        initial_topic: str | None = None,
    ) -> InterviewBlueprint:
        """Generate a structured, Hybrid-stage InterviewBlueprint from a knowledge profile."""
        repo_id = profile.repo_id.strip().lower()
        project_name = profile.project_name.strip() or repo_id
        purpose = profile.purpose.strip()
        problem_statement = profile.problem_statement.strip()

        verified_facts = _dedupe_preserve_order(list(profile.verified_facts))
        inferences = _dedupe_preserve_order(list(profile.inferences))
        unknown_areas = _dedupe_preserve_order(list(profile.unknown_areas))
        known_limitations = _dedupe_preserve_order(list(profile.known_limitations))

        if not purpose:
            unknown_areas = _dedupe_preserve_order(
                unknown_areas
                + ["Explicit project purpose statement is missing from repository profile."]
            )
        if not problem_statement:
            unknown_areas = _dedupe_preserve_order(
                unknown_areas + ["Explicit problem statement is missing from repository profile."]
            )

        all_module_paths = [m.file_path for m in profile.key_modules if m.file_path.strip()]
        concepts: list[BlueprintConcept] = []
        used_ids: set[str] = set()

        def register_concept(concept: BlueprintConcept) -> BlueprintConcept:
            base_id = concept.concept_id
            candidate_id = base_id
            suffix = 2
            while candidate_id in used_ids:
                candidate_id = f"{base_id}_{suffix}"
                suffix += 1
            if candidate_id != base_id:
                concept = concept.model_copy(update={"concept_id": candidate_id})
            used_ids.add(concept.concept_id)
            concepts.append(concept)
            return concept

        # ------------------------------------------------------------------
        # Stage 1 — Project Understanding
        # ------------------------------------------------------------------
        s1_purpose_evidence = _dedupe_preserve_order(
            [
                f"Project purpose: {purpose}" if purpose else "",
                f"Problem statement: {problem_statement}" if problem_statement else "",
                f"Target audience: {profile.target_audience}" if profile.target_audience else "",
                *verified_facts[:3],
            ]
        )
        c_purpose = register_concept(
            BlueprintConcept(
                concept_id="stage1_project_purpose",
                name="Project Purpose & Problem Statement",
                stage=InterviewStage.PROJECT_UNDERSTANDING,
                description=(
                    f"Assess candidate understanding of why '{project_name}' exists, the problem "
                    f"it solves ({problem_statement or 'unspecified problem'}), and its target "
                    f"users ({profile.target_audience})."
                ),
                priority=1,
                relevant_modules=all_module_paths[:3],
                evidence_references=s1_purpose_evidence or list(profile.evidence_references[:2]),
                dependencies=[],
                expected_understanding=[
                    "Articulate the core problem addressed by the repository",
                    "Identify the intended users or consumers and why this approach is useful",
                ],
                potential_follow_ups=[
                    "Probe how the project's scope differs from simpler or generic alternatives",
                ],
                investigation_angles=["purpose_and_value", "gap_clarification"],
                grounding_status="verified" if (purpose and problem_statement) else "sparse",
            )
        )

        if profile.core_functionality or profile.tech_stack:
            cap_summary = ", ".join(profile.core_functionality[:4]) or "core system workflows"
            stack_summary = ", ".join(profile.tech_stack[:5]) or "repository technology stack"
            cap_evidence = _dedupe_preserve_order(
                [
                    *[f"Capability: {cap}" for cap in profile.core_functionality[:4]],
                    f"Tech stack: {stack_summary}" if profile.tech_stack else "",
                    *profile.evidence_references[:3],
                ]
            )
            register_concept(
                BlueprintConcept(
                    concept_id="stage1_core_capabilities",
                    name="Core Functionality & Value Proposition",
                    stage=InterviewStage.PROJECT_UNDERSTANDING,
                    description=(
                        f"Examine how '{project_name}' delivers its primary capabilities "
                        f"({cap_summary}) using {stack_summary}."
                    ),
                    priority=2,
                    relevant_modules=all_module_paths[:4],
                    evidence_references=cap_evidence,
                    dependencies=[c_purpose.concept_id],
                    expected_understanding=[
                        "Explain the primary end-to-end capabilities exposed by the project",
                        "Connect core features back to user workflows and problem constraints",
                    ],
                    potential_follow_ups=[
                        "Clarify which capabilities are fully implemented versus constrained",
                    ],
                    investigation_angles=["purpose_and_value", "architecture_overview"],
                    grounding_status="verified" if profile.core_functionality else "inferred",
                )
            )

        # ------------------------------------------------------------------
        # Stage 2 — System Architecture
        # ------------------------------------------------------------------
        relationships = _build_component_relationships(profile.key_modules)
        arch_text = profile.system_architecture.strip()
        arch_evidence = _dedupe_preserve_order(
            [
                f"System architecture: {arch_text}" if arch_text else "",
                *relationships[:4],
                *profile.evidence_references[:4],
            ]
        )
        c_arch = register_concept(
            BlueprintConcept(
                concept_id="stage2_system_architecture",
                name="System Architecture & Component Boundaries",
                stage=InterviewStage.SYSTEM_ARCHITECTURE,
                description=(
                    "Investigate the overall system architecture "
                    f"({arch_text or 'module structure'}), component responsibilities, "
                    "and inter-module communication boundaries."
                ),
                priority=1,
                relevant_modules=all_module_paths[:5],
                evidence_references=arch_evidence,
                dependencies=[c_purpose.concept_id],
                expected_understanding=[
                    "Describe major system components and their separation of concerns",
                    "Explain how components communicate and where state or data is persisted",
                ],
                potential_follow_ups=[
                    "Probe coupling boundaries and how changes impact downstream modules",
                    "Ask about external integrations and persistence contracts",
                ],
                investigation_angles=[
                    "architecture_overview",
                    "design_rationale",
                    "data_flow",
                ],
                grounding_status="verified" if arch_text else "sparse",
            )
        )

        # Data flows -> interconnected Stage 2 concepts
        flow_concept_ids: list[str] = []
        for flow in profile.data_flows[:4]:
            c_flow = self._build_data_flow_concept(
                flow=flow,
                modules=profile.key_modules,
                evidence_pool=profile.evidence_references,
                verified_facts=verified_facts,
                parent_dep=c_arch.concept_id,
            )
            registered_flow = register_concept(c_flow)
            flow_concept_ids.append(registered_flow.concept_id)

        if relationships and not profile.data_flows:
            register_concept(
                BlueprintConcept(
                    concept_id="stage2_component_interactions",
                    name="Component Interactions & Dependencies",
                    stage=InterviewStage.SYSTEM_ARCHITECTURE,
                    description=(
                        "Trace how repository modules depend on each other and coordinate "
                        f"execution across {', '.join(all_module_paths[:4])}."
                    ),
                    priority=2,
                    relevant_modules=all_module_paths[:4],
                    evidence_references=relationships[:4],
                    dependencies=[c_arch.concept_id],
                    expected_understanding=[
                        "Explain dependency direction between modules",
                        "Trace data and control handoffs between components",
                    ],
                    potential_follow_ups=[
                        "Inspect failure propagation when an upstream dependency fails",
                    ],
                    investigation_angles=["data_flow", "architecture_overview"],
                    grounding_status="verified",
                )
            )

        # ------------------------------------------------------------------
        # Stage 3 — Engineering Decisions
        # ------------------------------------------------------------------
        stage2_deps = [c_arch.concept_id, *flow_concept_ids[:2]]
        decision_concept_ids: list[str] = []
        for idx, decision in enumerate(profile.engineering_decisions[:4]):
            c_dec = self._build_decision_concept(
                decision=decision,
                index=idx,
                modules=profile.key_modules,
                evidence_pool=profile.evidence_references,
                verified_facts=verified_facts,
                dependencies=[c_arch.concept_id],
            )
            registered_dec = register_concept(c_dec)
            decision_concept_ids.append(registered_dec.concept_id)

        if known_limitations or not decision_concept_ids:
            lim_summary = "; ".join(known_limitations[:3]) or (
                "reliability, performance, and scaling boundaries observed in the repository"
            )
            lim_evidence = _dedupe_preserve_order(
                [
                    *[f"Known limitation: {lim}" for lim in known_limitations[:4]],
                    *[f"Inference: {inf}" for inf in inferences[:2]],
                    *profile.evidence_references[:2],
                ]
            )
            register_concept(
                BlueprintConcept(
                    concept_id="stage3_limitations_and_tradeoffs",
                    name="Engineering Limitations, Reliability & Trade-offs",
                    stage=InterviewStage.ENGINEERING_DECISIONS,
                    description=(
                        "Evaluate awareness of architectural constraints and trade-offs: "
                        f"{lim_summary}."
                    ),
                    priority=2 if decision_concept_ids else 1,
                    relevant_modules=all_module_paths[:4],
                    evidence_references=lim_evidence,
                    dependencies=stage2_deps[:2],
                    expected_understanding=[
                        "Identify concrete engineering limits and why trade-offs were accepted",
                        "Reason about failure handling, reliability, and scaling bottlenecks",
                    ],
                    potential_follow_ups=[
                        "Explore how known limitations behave under concurrent load or failures",
                    ],
                    investigation_angles=[
                        "trade_offs_and_limitations",
                        "error_handling",
                        "concurrency_and_state",
                    ],
                    grounding_status="verified" if known_limitations else "inferred",
                )
            )

        # ------------------------------------------------------------------
        # Stage 4 — Implementation Investigation
        # ------------------------------------------------------------------
        ranked_modules = self._rank_modules(profile.key_modules, profile.data_flows)
        impl_deps = flow_concept_ids[:1] or [c_arch.concept_id]
        for mod in ranked_modules[:6]:
            c_mod = self._build_module_concept(
                mod=mod,
                evidence_pool=profile.evidence_references,
                verified_facts=verified_facts,
                dependencies=impl_deps,
            )
            register_concept(c_mod)

        # ------------------------------------------------------------------
        # Stage 5 — Adaptive Follow-ups
        # ------------------------------------------------------------------
        s5_evidence = _dedupe_preserve_order(
            [
                *[f"Unknown area: {u}" for u in unknown_areas[:3]],
                *[f"Inferred behavior: {inf}" for inf in inferences[:3]],
                *profile.evidence_references[:2],
            ]
        )
        register_concept(
            BlueprintConcept(
                concept_id="stage5_adaptive_synthesis_and_gaps",
                name="Cross-Cutting Gaps & Verification Follow-ups",
                stage=InterviewStage.ADAPTIVE_FOLLOW_UPS,
                description=(
                    "Resolve any unclear candidate explanations, unsupported technical claims, "
                    "contradictions against repository evidence, and deeper implications."
                ),
                priority=2,
                relevant_modules=all_module_paths[:4],
                evidence_references=s5_evidence,
                dependencies=decision_concept_ids[:1] or [c_arch.concept_id],
                expected_understanding=[
                    "Reconcile earlier claims with concrete repository code evidence",
                    "Demonstrate cohesive understanding across architecture, decisions, and code",
                ],
                potential_follow_ups=[
                    "Re-probe contradicted or partial claims from a different technical angle",
                ],
                investigation_angles=[
                    "contradiction_resolution",
                    "gap_clarification",
                    "edge_cases",
                ],
                grounding_status="inferred" if (inferences or unknown_areas) else "verified",
            )
        )

        # If caller supplied an initial_topic matching a concept, prioritize it within its stage
        if initial_topic and initial_topic.strip():
            topic_lower = initial_topic.strip().lower()
            for idx, concept in enumerate(concepts):
                modules_str = " ".join(concept.relevant_modules)
                haystack = f"{concept.name} {concept.description} {modules_str}".lower()
                if topic_lower in haystack and concept.priority > 1:
                    concepts[idx] = concept.model_copy(update={"priority": 1})

        # Sort concepts by Hybrid stage order -> priority -> original order
        indexed_concepts = list(enumerate(concepts))
        indexed_concepts.sort(key=lambda pair: (pair[1].stage.order, pair[1].priority, pair[0]))

        final_concepts: list[BlueprintConcept] = []
        for order_idx, (_, concept) in enumerate(indexed_concepts, start=1):
            final_concepts.append(concept.model_copy(update={"suggested_order": order_idx}))

        stages, coverage_reqs = self._build_stage_blueprints(final_concepts)
        suggested_order = [c.concept_id for c in final_concepts]

        objectives = _dedupe_preserve_order(
            [
                f"Verify candidate's grasp of '{project_name}' purpose and problem domain",
                (
                    f"Assess architectural comprehension across {len(profile.key_modules)} "
                    f"key modules and {len(profile.data_flows)} data flows"
                ),
                "Probe rationale and trade-offs behind documented engineering decisions",
                "Validate implementation-level grounding in actual source files and symbols",
                "Resolve unsupported claims, contradictions, and knowledge gaps adaptively",
            ]
        )

        bp_hash = hashlib.sha256(
            f"{repo_id}:{profile.content_hash}:{interview_type}:{difficulty}".encode()
        ).hexdigest()[:12]

        return InterviewBlueprint(
            blueprint_id=f"bp_{bp_hash}",
            repo_id=repo_id,
            content_hash=profile.content_hash,
            project_name=project_name,
            purpose=purpose or "Purpose not explicitly documented in repository profile.",
            problem_statement=(
                problem_statement
                or "Problem statement not explicitly documented in repository profile."
            ),
            interview_type=interview_type,
            difficulty=difficulty,
            interview_objectives=objectives,
            stages=stages,
            concepts=final_concepts,
            suggested_investigation_order=suggested_order,
            coverage_requirements=coverage_reqs,
            verified_facts=verified_facts,
            reasonable_inferences=inferences,
            known_limitations=known_limitations,
            unknown_areas=unknown_areas,
            is_sparse_fallback=not bool(profile.key_modules or profile.data_flows),
        )

    def generate_fallback(
        self,
        repo_id: str,
        initial_topic: str | None = None,
        interview_type: str = "system_design",
        difficulty: str = "medium",
        content_hash: str = "fallback",
    ) -> InterviewBlueprint:
        """Generate an honest, non-fabricated fallback blueprint when no profile is cached."""
        normalized_repo = repo_id.strip().lower()
        topic_label = initial_topic.strip() if initial_topic and initial_topic.strip() else None

        concepts = [
            BlueprintConcept(
                concept_id="stage1_project_purpose",
                name="Project Purpose & Problem Scope",
                stage=InterviewStage.PROJECT_UNDERSTANDING,
                description=(
                    "Establish the high-level purpose, target users, and problem "
                    f"addressed by '{normalized_repo}'."
                ),
                priority=1,
                suggested_order=1,
                expected_understanding=[
                    "Explain what the repository does and why it was built",
                ],
                potential_follow_ups=["Clarify primary user workflows and system boundaries"],
                investigation_angles=["purpose_and_value", "gap_clarification"],
                grounding_status="sparse",
            ),
            BlueprintConcept(
                concept_id="stage2_system_architecture",
                name=topic_label or "Core Architecture & Module Boundaries",
                stage=InterviewStage.SYSTEM_ARCHITECTURE,
                description=(
                    "Explore major components, data flow, and boundaries within "
                    f"'{normalized_repo}' grounded in retrieved RAG chunks."
                ),
                priority=1,
                dependencies=["stage1_project_purpose"],
                suggested_order=2,
                expected_understanding=[
                    "Identify primary modules and how data flows between them",
                ],
                potential_follow_ups=[
                    "Probe storage, external integrations, and component coupling"
                ],
                investigation_angles=["architecture_overview", "data_flow"],
                grounding_status="sparse",
            ),
            BlueprintConcept(
                concept_id="stage3_engineering_decisions",
                name="Engineering Decisions & Trade-offs",
                stage=InterviewStage.ENGINEERING_DECISIONS,
                description=(
                    "Investigate technology choices, reliability trade-offs, and limitations "
                    f"in '{normalized_repo}'."
                ),
                priority=1,
                dependencies=["stage2_system_architecture"],
                suggested_order=3,
                expected_understanding=[
                    "Explain design trade-offs, failure modes, and operational constraints",
                ],
                potential_follow_ups=["Probe alternative designs and scaling limits"],
                investigation_angles=["design_rationale", "trade_offs_and_limitations"],
                grounding_status="sparse",
            ),
            BlueprintConcept(
                concept_id="stage4_implementation_mechanics",
                name="Implementation Mechanics & Error Handling",
                stage=InterviewStage.IMPLEMENTATION_INVESTIGATION,
                description=(
                    "Examine concrete code paths, data structures, and error handling "
                    f"in '{normalized_repo}'."
                ),
                priority=1,
                dependencies=["stage2_system_architecture"],
                suggested_order=4,
                expected_understanding=[
                    "Reference concrete source files, functions, and edge-case handling",
                ],
                potential_follow_ups=["Probe error recovery and concurrency behavior"],
                investigation_angles=[
                    "implementation_mechanics",
                    "error_handling",
                    "edge_cases",
                ],
                grounding_status="sparse",
            ),
            BlueprintConcept(
                concept_id="stage5_adaptive_synthesis_and_gaps",
                name="Adaptive Verification & Follow-ups",
                stage=InterviewStage.ADAPTIVE_FOLLOW_UPS,
                description=(
                    "Revisit unclear explanations, verify claims against retrieved code, "
                    "and resolve knowledge gaps."
                ),
                priority=2,
                dependencies=["stage3_engineering_decisions"],
                suggested_order=5,
                expected_understanding=[
                    "Reconcile candidate assertions with concrete repository evidence",
                ],
                potential_follow_ups=["Clarify remaining ambiguities"],
                investigation_angles=["contradiction_resolution", "gap_clarification"],
                grounding_status="sparse",
            ),
        ]

        stages, coverage_reqs = self._build_stage_blueprints(concepts)
        return InterviewBlueprint(
            blueprint_id=f"bp_fallback_{_slugify(normalized_repo, 20)}",
            repo_id=normalized_repo,
            content_hash=content_hash,
            project_name=normalized_repo,
            purpose=(
                "No cached RepositoryKnowledgeProfile available; relying on live RAG retrieval."
            ),
            problem_statement="Unknown without cached repository profile.",
            interview_type=interview_type,
            difficulty=difficulty,
            interview_objectives=[
                (
                    f"Evaluate understanding of '{normalized_repo}' via Hybrid "
                    "5-stage progression"
                ),
                "Ground all follow-up investigations in live RAG-retrieved code chunks",
            ],
            stages=stages,
            concepts=concepts,
            suggested_investigation_order=[c.concept_id for c in concepts],
            coverage_requirements=coverage_reqs,
            unknown_areas=[
                (
                    "Cached RepositoryKnowledgeProfile was not found; module inventory "
                    "and pre-extracted decisions are unknown."
                ),
            ],
            is_sparse_fallback=True,
        )

    def _build_data_flow_concept(
        self,
        flow: DataFlowSummary,
        modules: list[ModuleSummary],
        evidence_pool: list[str],
        verified_facts: list[str],
        parent_dep: str,
    ) -> BlueprintConcept:
        flow_text = (
            f"{flow.flow_name} {flow.description} {flow.entry_point} {' '.join(flow.stages)}"
        )
        matched_modules = _match_modules_for_text(flow_text, modules)
        evidence = _dedupe_preserve_order(
            [
                f"Entry point: {flow.entry_point}" if flow.entry_point else "",
                f"Stages: {' -> '.join(flow.stages)}" if flow.stages else "",
                *_match_evidence_for_terms(
                    [flow.flow_name, flow.entry_point, *matched_modules],
                    evidence_pool,
                    verified_facts,
                ),
            ]
        )
        return BlueprintConcept(
            concept_id=f"stage2_flow_{_slugify(flow.flow_name)}",
            name=f"Data Flow: {flow.flow_name}",
            stage=InterviewStage.SYSTEM_ARCHITECTURE,
            description=(
                f"Trace end-to-end execution of '{flow.flow_name}' starting at "
                f"'{flow.entry_point}': {flow.description}"
            ),
            priority=1 if flow.stages else 2,
            relevant_modules=matched_modules,
            evidence_references=evidence,
            dependencies=[parent_dep],
            expected_understanding=[
                (
                    f"Trace data transitions from '{flow.entry_point}' through "
                    f"{', '.join(flow.stages[:4]) or 'pipeline stages'}"
                ),
                "Explain contracts and failure boundaries between stages",
            ],
            potential_follow_ups=[
                "Probe what happens if an intermediate stage fails or produces partial state",
            ],
            investigation_angles=["data_flow", "error_handling", "architecture_overview"],
            grounding_status="verified" if (flow.entry_point or flow.stages) else "inferred",
        )

    def _build_decision_concept(
        self,
        decision: DecisionSummary,
        index: int,
        modules: list[ModuleSummary],
        evidence_pool: list[str],
        verified_facts: list[str],
        dependencies: list[str],
    ) -> BlueprintConcept:
        dec_text = f"{decision.decision} {decision.rationale} {' '.join(decision.trade_offs)}"
        matched_modules = _match_modules_for_text(dec_text, modules)
        evidence = _dedupe_preserve_order(
            [
                f"Decision: {decision.decision}",
                f"Rationale: {decision.rationale}" if decision.rationale else "",
                *[f"Trade-off: {t}" for t in decision.trade_offs[:3]],
                *_match_evidence_for_terms(
                    [decision.decision, *matched_modules],
                    evidence_pool,
                    verified_facts,
                ),
            ]
        )
        short_title = decision.decision[:60].rstrip(".")
        return BlueprintConcept(
            concept_id=f"stage3_dec_{_slugify(short_title, 28)}_{index + 1}",
            name=f"Design Decision: {short_title}",
            stage=InterviewStage.ENGINEERING_DECISIONS,
            description=(
                f"Examine why the project chose: {decision.decision}. "
                f"Rationale: {decision.rationale}."
            ),
            priority=1 if decision.trade_offs else 2,
            relevant_modules=matched_modules,
            evidence_references=evidence,
            dependencies=dependencies,
            expected_understanding=[
                "Explain the rationale and constraints behind this architectural choice",
                "Discuss concrete trade-offs and rejected alternatives",
            ],
            potential_follow_ups=[
                "Explore scaling, security, or operational failure implications of this decision",
            ],
            investigation_angles=[
                "design_rationale",
                "trade_offs_and_limitations",
                "concurrency_and_state",
            ],
            grounding_status="verified" if decision.rationale else "inferred",
        )

    def _build_module_concept(
        self,
        mod: ModuleSummary,
        evidence_pool: list[str],
        verified_facts: list[str],
        dependencies: list[str],
    ) -> BlueprintConcept:
        symbols_str = ", ".join(mod.key_symbols[:4])
        evidence = _dedupe_preserve_order(
            [
                f"Module: {mod.file_path}",
                f"Key symbols: {symbols_str}" if symbols_str else "",
                *_match_evidence_for_terms(
                    [mod.file_path, *mod.key_symbols],
                    evidence_pool,
                    verified_facts,
                ),
            ]
        )
        file_label = mod.file_path.rsplit("/", 1)[-1]
        return BlueprintConcept(
            concept_id=f"stage4_impl_{_slugify(mod.file_path, 32)}",
            name=f"Implementation: {file_label}",
            stage=InterviewStage.IMPLEMENTATION_INVESTIGATION,
            description=(
                f"Inspect implementation details in '{mod.file_path}' ({mod.purpose})"
                + (f", focusing on symbols: {symbols_str}." if symbols_str else ".")
            ),
            priority=1 if (mod.key_symbols and mod.dependencies) else 2,
            relevant_modules=[mod.file_path],
            evidence_references=evidence,
            dependencies=dependencies,
            expected_understanding=[
                f"Explain how '{mod.file_path}' implements its responsibility",
                "Detail error handling, edge cases, and internal data structures",
            ],
            potential_follow_ups=[
                f"Probe error recovery and boundary checks inside '{mod.file_path}'",
                f"Explore concurrency, state mutation, or performance in '{mod.file_path}'",
            ],
            investigation_angles=[
                "implementation_mechanics",
                "error_handling",
                "edge_cases",
                "design_rationale",
                "concurrency_and_state",
            ],
            grounding_status="verified" if mod.key_symbols else "inferred",
        )

    def _rank_modules(
        self,
        modules: list[ModuleSummary],
        flows: list[DataFlowSummary],
    ) -> list[ModuleSummary]:
        """Rank modules by centrality (references in data flows, symbols, and dependencies)."""
        flow_blob = " ".join(
            f"{f.flow_name} {f.description} {f.entry_point} {' '.join(f.stages)}" for f in flows
        ).lower()

        def score_module(mod: ModuleSummary) -> tuple[int, int, int]:
            stem = mod.file_path.rsplit("/", 1)[-1].rsplit(".", 1)[0].lower()
            in_flow = 1 if (mod.file_path.lower() in flow_blob or stem in flow_blob) else 0
            return (in_flow, len(mod.key_symbols), len(mod.dependencies))

        return sorted(modules, key=score_module, reverse=True)

    def _build_stage_blueprints(
        self,
        concepts: list[BlueprintConcept],
    ) -> tuple[list[StageBlueprint], dict[str, int]]:
        stage_objectives_map: dict[InterviewStage, list[str]] = {
            InterviewStage.PROJECT_UNDERSTANDING: [
                "Verify project purpose, problem statement, target users, and core capabilities",
            ],
            InterviewStage.SYSTEM_ARCHITECTURE: [
                (
                    "Investigate component responsibilities, communication, "
                    "data flows, and persistence"
                ),
            ],
            InterviewStage.ENGINEERING_DECISIONS: [
                "Evaluate technology choices, design trade-offs, reliability, and limits",
            ],
            InterviewStage.IMPLEMENTATION_INVESTIGATION: [
                "Inspect concrete modules, execution paths, error handling, and edge cases",
            ],
            InterviewStage.ADAPTIVE_FOLLOW_UPS: [
                "Resolve unclear explanations, unsupported claims, and deep follow-ups",
            ],
        }
        completion_criteria_map: dict[InterviewStage, str] = {
            InterviewStage.PROJECT_UNDERSTANDING: (
                "Candidate clearly explains project purpose, problem, and core value."
            ),
            InterviewStage.SYSTEM_ARCHITECTURE: (
                "Candidate demonstrates accurate understanding of major components and data flow."
            ),
            InterviewStage.ENGINEERING_DECISIONS: (
                "Candidate explains rationale, trade-offs, and engineering limitations."
            ),
            InterviewStage.IMPLEMENTATION_INVESTIGATION: (
                "Candidate grounds explanations in concrete files, symbols, and edge cases."
            ),
            InterviewStage.ADAPTIVE_FOLLOW_UPS: (
                "Outstanding contradictions, unsupported claims, or gaps are addressed."
            ),
        }

        stages: list[StageBlueprint] = []
        coverage_reqs: dict[str, int] = {}
        for stage in HYBRID_STAGE_ORDER:
            stage_concepts = [c for c in concepts if c.stage == stage]
            min_cov = 1 if stage_concepts and stage != InterviewStage.ADAPTIVE_FOLLOW_UPS else 0
            coverage_reqs[stage.value] = min_cov
            stages.append(
                StageBlueprint(
                    stage=stage,
                    title=stage.display_title,
                    order=stage.order,
                    objectives=stage_objectives_map[stage],
                    concept_ids=[c.concept_id for c in stage_concepts],
                    minimum_concepts_to_cover=min_cov,
                    completion_criteria=completion_criteria_map[stage],
                )
            )
        return stages, coverage_reqs
