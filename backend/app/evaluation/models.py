"""Pydantic schemas and data contracts for LLM-based answer evaluation and fact-checking."""

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, model_validator

from backend.app.interview.engine.models import AnswerEvaluationResult, ContextChunkRef


class ClaimCategory(StrEnum):
    """Categorization of a technical assertion made by a candidate."""

    ARCHITECTURE = "architecture"
    IMPLEMENTATION = "implementation"
    DEPENDENCY = "dependency"
    ERROR_HANDLING = "error_handling"
    DATA_FLOW = "data_flow"
    GENERAL_CONCEPT = "general_concept"
    MOTIVATION = "motivation"
    BENCHMARK = "benchmark"
    HYPOTHETICAL = "hypothetical"
    NEGATION = "negation"
    UNCERTAINTY = "uncertainty"
    CORRECTION = "correction"


class ClaimVerdict(StrEnum):
    """Fact-checking verdict for a candidate claim against repository evidence."""

    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    UNVERIFIED_INSUFFICIENT_EVIDENCE = "unverified_insufficient_evidence"
    GENERAL_KNOWLEDGE = "general_knowledge"


class EvidenceBasis(StrEnum):
    """Fine-grained epistemic classification distinguishing verification strength."""

    VERIFIED_IMPLEMENTATION = "verified_implementation"
    DOCUMENTED = "documented"
    REASONABLE_INFERENCE = "reasonable_inference"
    CANDIDATE_REPORTED = "candidate_reported"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    UNSUPPORTED = "unsupported"
    CONTRADICTED = "contradicted"


class EvaluationConfidence(StrEnum):
    """Internal assessment of deterministic evaluator epistemic sufficiency."""

    HIGH_CONFIDENCE = "high_confidence"
    PARTIAL_CONFIDENCE = "partial_confidence"
    SEMANTIC_REVIEW_REQUIRED = "semantic_review_required"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class SemanticReviewReason(StrEnum):
    """Machine-readable diagnostic flags explaining why semantic review is warranted."""

    AMBIGUOUS_CLAIM_SCOPE = "ambiguous_claim_scope"
    CONFLICTING_EVIDENCE = "conflicting_evidence"
    WEAK_EVIDENCE_SUPPORT = "weak_evidence_support"
    MIXED_CORRECT_AND_INCORRECT = "mixed_correct_and_incorrect"
    HYPOTHETICAL_REASONING = "hypothetical_reasoning"
    UNCERTAIN_SEMANTIC_RELEVANCE = "uncertain_semantic_relevance"
    COMPLEX_ENGINEERING_TRADEOFF = "complex_engineering_tradeoff"
    UNRESOLVED_CONTRADICTION = "unresolved_contradiction"
    INSUFFICIENT_REPOSITORY_CONTEXT = "insufficient_repository_context"
    NEGATION_OR_CONTRAST_AMBIGUITY = "negation_or_contrast_ambiguity"
    COEXISTING_TECH_NEEDS_SEMANTIC_CHECK = "coexisting_tech_needs_semantic_check"


class EvaluationMode(StrEnum):
    """Operational mode controlling deterministic vs future semantic evaluation."""

    DETERMINISTIC = "deterministic"
    SHADOW = "shadow"
    HYBRID = "hybrid"


class DiscrepancySeverity(StrEnum):
    """Severity classification for a contradiction or factual discrepancy."""

    MINOR = "minor"
    MODERATE = "moderate"
    CRITICAL = "critical"


class ExtractedClaim(BaseModel):
    """Atomic technical assertion extracted from a candidate's answer."""

    claim_id: str = Field(..., min_length=1, description="Unique claim identifier, e.g. 'c1'")
    statement: str = Field(..., min_length=1, description="Concrete technical assertion")
    category: ClaimCategory = Field(
        default=ClaimCategory.IMPLEMENTATION, description="Classification of the technical claim"
    )
    quote: str | None = Field(
        default=None, description="Direct quote from candidate answer supporting extraction"
    )
    polarity: str = Field(
        default="affirmative",
        description="Clause polarity ('affirmative', 'negated', 'conditional', 'uncertain')",
    )
    role_scope: str | None = Field(
        default=None,
        description="Asserted subsystem/role scope (e.g. 'cache', 'database', 'events', 'auth')",
    )
    environment: str | None = Field(
        default=None,
        description="Asserted runtime environment ('local_dev', 'test', 'production', or None)",
    )
    is_exclusivity_claim: bool = Field(
        default=False,
        description="True when claim asserts exclusive usage ('only in', 'exclusively')",
    )
    is_retracted: bool = Field(
        default=False,
        description="True when claim states an earlier retracted error corrected in the same turn",
    )


class EvidenceCitation(BaseModel):
    """Specific code citation supporting or refuting a technical claim."""

    file_path: str = Field(..., min_length=1, description="Repository file path")
    start_line: int | None = Field(default=None, ge=1, description="1-based start line")
    end_line: int | None = Field(default=None, ge=1, description="1-based end line")
    symbol_name: str | None = Field(
        default=None, description="Enclosing class, function, or symbol name"
    )
    snippet: str | None = Field(
        default=None, description="Direct code excerpt from repository context"
    )
    rationale: str | None = Field(
        default=None,
        description="Per-citation explanation tied strictly to this specific file/snippet",
    )
    evidence_basis: EvidenceBasis | None = Field(
        default=None,
        description="Epistemic strength of this specific citation",
    )

    @model_validator(mode="after")
    def validate_line_range(self) -> "EvidenceCitation":
        """Ensure end_line is greater than or equal to start_line when both are set."""
        if self.start_line is not None and self.end_line is not None:
            if self.end_line < self.start_line:
                msg = (
                    f"end_line ({self.end_line}) cannot be less than "
                    f"start_line ({self.start_line})."
                )
                raise ValueError(msg)
        return self

    @classmethod
    def from_context_chunk(
        cls, chunk: ContextChunkRef, snippet_max_length: int = 250
    ) -> "EvidenceCitation":
        """Factory method to construct an EvidenceCitation from a ContextChunkRef."""
        snippet = chunk.content[:snippet_max_length] if chunk.content else None
        return cls(
            file_path=chunk.file_path,
            start_line=chunk.start_line,
            end_line=chunk.end_line,
            symbol_name=chunk.symbol_name,
            snippet=snippet,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvidenceCitation":
        """Construct an EvidenceCitation from a raw dictionary (e.g. from Chroma/RAG search)."""
        return cls(
            file_path=str(data.get("file_path", "unknown")),
            start_line=data.get("start_line"),
            end_line=data.get("end_line"),
            symbol_name=data.get("symbol_name"),
            snippet=data.get("snippet") or data.get("content"),
        )


class ClaimVerification(BaseModel):
    """Fact-checking verification assessment for an extracted candidate claim."""

    claim_id: str = Field(..., min_length=1, description="Referenced claim identifier")
    verdict: ClaimVerdict = Field(..., description="Fact-checking verdict")
    reasoning: str = Field(..., min_length=1, description="Technical rationale for the verdict")
    citations: list[EvidenceCitation] = Field(
        default_factory=list, description="Repository code citations supporting this verdict"
    )
    contradiction_detail: str | None = Field(
        default=None, description="Explanation of contradiction if verdict is CONTRADICTED"
    )
    evidence_basis: EvidenceBasis | None = Field(
        default=None,
        description=(
            "Fine-grained evidentiary distinction (verified implementation vs documented "
            "vs inference vs candidate-reported vs insufficient vs unsupported vs contradicted)"
        ),
    )

    @model_validator(mode="after")
    def validate_verdict_consistency(self) -> "ClaimVerification":
        """Validate logical consistency between verdict and contradiction details."""
        if self.verdict == ClaimVerdict.CONTRADICTED and not self.contradiction_detail:
            # If contradiction detail wasn't explicitly populated, populate from reasoning
            self.contradiction_detail = self.reasoning
        return self


class DiscrepancyReport(BaseModel):
    """Detailed report of a contradiction between candidate claim and actual repository code."""

    discrepancy_id: str = Field(..., min_length=1, description="Unique discrepancy identifier")
    claim_id: str = Field(..., min_length=1, description="ID of the contradicted claim")
    claimed_assertion: str = Field(
        ..., min_length=1, description="What the candidate explicitly claimed"
    )
    actual_codebase_behavior: str = Field(
        ..., min_length=1, description="What the repository code actually does"
    )
    severity: DiscrepancySeverity = Field(
        default=DiscrepancySeverity.MODERATE, description="Assessed severity of the discrepancy"
    )
    evidence_citations: list[EvidenceCitation] = Field(
        default_factory=list, description="Citations to contradicting code in repository"
    )
    explanation: str = Field(
        ..., min_length=1, description="Clear technical explanation of the contradiction"
    )


class DimensionScore(BaseModel):
    """Detailed score and rationale for an individual rubric dimension on a 1-5 scale."""

    score: float = Field(
        ..., ge=1.0, le=5.0, description="Rubric score bounded strictly between 1.0 and 5.0"
    )
    rationale: str = Field(..., min_length=1, description="Justification for the awarded score")
    strengths: list[str] = Field(
        default_factory=list, description="Observed strengths in this dimension"
    )
    gaps: list[str] = Field(
        default_factory=list, description="Observed gaps or shortcomings in this dimension"
    )
    applicable: bool = Field(
        default=True,
        description="False when this dimension is outside the asked question's scope",
    )
    weight: float = Field(
        default=1.0,
        ge=0.0,
        description="Normalized contribution weight when aggregating applicable dimensions",
    )


class EvaluationDimensions(BaseModel):
    """The four core rubric dimensions defined by Phase 4 roadmap, each on a 1.0-5.0 scale."""

    technical_accuracy: DimensionScore = Field(
        ..., description="Factual correctness and alignment with code / CS principles (1-5)"
    )
    implementation_depth: DimensionScore = Field(
        ..., description="Depth of technical detail, mechanics, and concrete execution (1-5)"
    )
    architectural_clarity: DimensionScore = Field(
        ..., description="Clarity of component boundaries, trade-offs, and design patterns (1-5)"
    )
    edge_case_awareness: DimensionScore = Field(
        ..., description="Handling of failure modes, invalid inputs, and concurrency (1-5)"
    )

    def average_score(self) -> float:
        """Weighted mean across applicable dimensions on a 1.0-5.0 scale."""
        dims = (
            self.technical_accuracy,
            self.implementation_depth,
            self.architectural_clarity,
            self.edge_case_awareness,
        )
        applicable_dims = [d for d in dims if d.applicable]
        if not applicable_dims:
            applicable_dims = list(dims)
        weights = [max(0.0, float(d.weight)) for d in applicable_dims]
        total_w = sum(weights)
        if total_w <= 0.0:
            return round(sum(d.score for d in applicable_dims) / len(applicable_dims), 2)
        weighted_sum = sum(d.score * w for d, w in zip(applicable_dims, weights, strict=False))
        return round(weighted_sum / total_w, 2)

    def to_ten_scale(self) -> float:
        """Convert the average 1.0-5.0 score to a normalized 0.0-10.0 score."""
        return round(self.average_score() * 2.0, 1)


class EnhancedEvaluationResult(AnswerEvaluationResult):
    """Comprehensive evaluation combining legacy Phase 3 contracts with Phase 4 fact-checking.

    Inherits directly from AnswerEvaluationResult to guarantee 100% backward compatibility
    with Phase 3 graph nodes, API responses, and test assertions.
    """

    # Retain existing 0-10 fields with default values derivable from dimensions
    technical_accuracy: float = Field(
        default=0.0, ge=0.0, le=10.0, description="Score for correctness on 0-10 scale"
    )
    codebase_grounding: float = Field(
        default=0.0,
        ge=0.0,
        le=10.0,
        description="Score for repository code grounding on 0-10 scale",
    )
    reasoning_and_depth: float = Field(
        default=0.0, ge=0.0, le=10.0, description="Score for depth and reasoning on 0-10 scale"
    )
    overall_score: float = Field(
        default=0.0, ge=0.0, le=10.0, description="Aggregate score on 0-10 scale"
    )

    # Detailed Phase 4 dimensions on 1-5 scale
    dimensions: EvaluationDimensions | None = Field(
        default=None, description="Detailed 4-dimension rubric scores on 1-5 scale"
    )

    # Fact-checking and claim verification artifacts
    claims: list[ExtractedClaim] = Field(
        default_factory=list, description="Technical claims extracted from answer"
    )
    verifications: list[ClaimVerification] = Field(
        default_factory=list, description="Evidence verification for each claim"
    )
    discrepancies: list[DiscrepancyReport] = Field(
        default_factory=list, description="Contradictions detected against repository code"
    )
    grounded_in_evidence: bool = Field(
        default=True, description="Whether claims are grounded in repository evidence"
    )
    confidence_score: float = Field(
        default=1.0, ge=0.0, le=1.0, description="Evaluator confidence in the assessment"
    )
    confidence_status: EvaluationConfidence = Field(
        default=EvaluationConfidence.HIGH_CONFIDENCE,
        description="Deterministic evaluation sufficiency category (not a probability)",
    )
    semantic_review_required: bool = Field(
        default=False,
        description="True when semantic ambiguity or mixed claims warrant LLM semantic review",
    )
    semantic_review_reasons: list[SemanticReviewReason] = Field(
        default_factory=list,
        description="Machine-readable triggers for semantic evaluation routing",
    )
    evaluation_mode: EvaluationMode = Field(
        default=EvaluationMode.DETERMINISTIC,
        description="Mode that produced official scores (deterministic operational in 8D.1)",
    )
    relevance_similarity: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
        description="Optional embedding relevance similarity between question and answer",
    )

    @model_validator(mode="before")
    @classmethod
    def populate_defaults_from_dimensions(cls, data: Any) -> Any:
        """If dimensions are provided and legacy 0-10 fields are not explicitly set, derive them."""
        if not isinstance(data, dict):
            return data

        dims_raw = data.get("dimensions")
        if dims_raw:
            # Handle both EvaluationDimensions instance and raw dict
            if isinstance(dims_raw, EvaluationDimensions):
                tech_score = dims_raw.technical_accuracy.score
                depth_score = dims_raw.implementation_depth.score
                avg_score = dims_raw.average_score()
            elif isinstance(dims_raw, dict):
                raw_dims = [
                    dims_raw.get("technical_accuracy", {}),
                    dims_raw.get("implementation_depth", {}),
                    dims_raw.get("architectural_clarity", {}),
                    dims_raw.get("edge_case_awareness", {}),
                ]

                def _dim_val(d: Any, key: str, default: Any) -> Any:
                    return d.get(key, default) if isinstance(d, dict) else getattr(d, key, default)

                tech_score = float(_dim_val(raw_dims[0], "score", 3.0))
                depth_score = float(_dim_val(raw_dims[1], "score", 3.0))
                app_items = [
                    (float(_dim_val(d, "score", 3.0)), float(_dim_val(d, "weight", 1.0)))
                    for d in raw_dims
                    if bool(_dim_val(d, "applicable", True))
                ]
                if not app_items:
                    app_items = [
                        (float(_dim_val(d, "score", 3.0)), 1.0) for d in raw_dims
                    ]
                total_w = sum(max(0.0, w) for _, w in app_items)
                if total_w > 0.0:
                    avg_score = sum(s * max(0.0, w) for s, w in app_items) / total_w
                else:
                    avg_score = sum(s for s, _ in app_items) / len(app_items)
            else:
                tech_score, depth_score, avg_score = 3.0, 3.0, 3.0

            if "technical_accuracy" not in data or data["technical_accuracy"] == 0.0:
                data["technical_accuracy"] = round(tech_score * 2.0, 1)

            if "reasoning_and_depth" not in data or data["reasoning_and_depth"] == 0.0:
                data["reasoning_and_depth"] = round(depth_score * 2.0, 1)

            if "overall_score" not in data or data["overall_score"] == 0.0:
                data["overall_score"] = round(avg_score * 2.0, 1)

            if "codebase_grounding" not in data or data["codebase_grounding"] == 0.0:
                # Derive from verification ratio if verifications exist, otherwise match tech_acc
                verifs = data.get("verifications", [])
                if verifs and isinstance(verifs, list):
                    supported_count = sum(
                        1
                        for v in verifs
                        if (isinstance(v, dict) and v.get("verdict") == ClaimVerdict.SUPPORTED)
                        or (
                            isinstance(v, ClaimVerification)
                            and v.verdict == ClaimVerdict.SUPPORTED
                        )
                    )
                    ratio = supported_count / max(len(verifs), 1)
                    data["codebase_grounding"] = round(ratio * 10.0, 1)
                else:
                    data["codebase_grounding"] = data["technical_accuracy"]

        return data
