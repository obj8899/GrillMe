"""Pydantic schemas for structured interview engine generation and evaluation contracts."""

import re

from pydantic import BaseModel, Field

CANONICAL_EVALUATION_DIMENSIONS: tuple[str, ...] = (
    "technical_accuracy",
    "implementation_depth",
    "architectural_clarity",
    "edge_case_awareness",
)

_PURPOSE_QUESTION_RE = re.compile(
    r"\b(?:purpose|problem|challenges?|led you to build|why did you build|why was|"
    r"intended users|primary users|target users|target audience|motivation|"
    r"main value|user experience|who relies)\b",
    re.IGNORECASE,
)
_EDGE_CASE_QUESTION_RE = re.compile(
    r"\b(?:error|errors|exception|exceptions|timeout|timeouts|invalid|fail|failure|"
    r"failures|degrade|degrades|unavailable|unreachable|edge case|edge-case|"
    r"concurren\w*|race condition|deadlock|retry|retries|fallback|guard|guards|"
    r"validat\w*|health check|security|rate limit\w*|corner case)\b",
    re.IGNORECASE,
)
_ARCHITECTURE_QUESTION_RE = re.compile(
    r"\b(?:architect\w*|responsibilit\w*|boundar\w*|component\w*|communicat\w*|"
    r"interact\w*|divide|separate|separation|decoupl\w*|data flow|lifecycle|"
    r"persisten\w*|storage|integrat\w*|layout)\b",
    re.IGNORECASE,
)
_DECISION_QUESTION_RE = re.compile(
    r"\b(?:why did|why choose|led to the choice|design consideration\w*|trade[- ]?off\w*|"
    r"alternative\w*|rather than|instead of|constraint\w*|rationale|ordering|"
    r"scalab\w*|suppose|what if|if you (?:were to|had to))\b",
    re.IGNORECASE,
)
_IMPLEMENTATION_QUESTION_RE = re.compile(
    r"\b(?:function|method|class|module logic|algorithm\w*|data structure\w*|"
    r"execution path\w*|execution flow|code[- ]level|internal state|state transition\w*|"
    r"pragma|query|parse|serialize|checkpoint\w*|checkpointer)\b|"
    r"`[A-Za-z_][A-Za-z0-9_]*\(\)`|`[a-z_][a-z0-9_]+_[a-z0-9_]+`",
    re.IGNORECASE,
)
_FOLLOWUP_RECONCILE_RE = re.compile(
    r"\b(?:earlier you|you mentioned|you noted|clarify|reconcile|fit together|"
    r"did you measure|verify|what evidence|expand briefly)\b",
    re.IGNORECASE,
)


def _normalize_weights(raw_weights: dict[str, float]) -> dict[str, float]:
    total = sum(max(0.0, w) for w in raw_weights.values())
    if total <= 0.0:
        equal = round(1.0 / max(1, len(raw_weights)), 4)
        return {k: equal for k in raw_weights}
    return {k: round(max(0.0, w) / total, 4) for k, w in raw_weights.items()}


def infer_question_dimension_policy(
    question_text: str,
    rubric: "EvaluationRubric | dict[str, object] | None" = None,
    *,
    stage: str | None = None,
    investigation_angle: str | None = None,
    follow_up_type: str | None = None,
) -> tuple[list[str], dict[str, float]]:
    """Infer applicable evaluation dimensions and normalized weights from question & intent.

    Question text and explicit intent signals take precedence over stage defaults so that
    candidates are never penalized for dimensions a question did not ask about.
    """
    explicit_dims: list[str] | None = None
    explicit_weights: dict[str, float] | None = None
    r_stage = stage
    r_angle = investigation_angle

    if isinstance(rubric, EvaluationRubric):
        explicit_dims = rubric.applicable_dimensions
        explicit_weights = rubric.dimension_weights
        r_stage = r_stage or rubric.stage
        r_angle = r_angle or rubric.investigation_angle
    elif isinstance(rubric, dict):
        raw_d = rubric.get("applicable_dimensions")
        if isinstance(raw_d, list) and raw_d:
            explicit_dims = [str(d) for d in raw_d if str(d) in CANONICAL_EVALUATION_DIMENSIONS]
        raw_w = rubric.get("dimension_weights")
        if isinstance(raw_w, dict) and raw_w:
            explicit_weights = {
                str(k): float(v)
                for k, v in raw_w.items()
                if str(k) in CANONICAL_EVALUATION_DIMENSIONS and isinstance(v, (int, float))
            }
        if not r_stage and rubric.get("stage"):
            r_stage = str(rubric["stage"])
        if not r_angle and rubric.get("investigation_angle"):
            r_angle = str(rubric["investigation_angle"])

    if explicit_dims:
        valid_dims = [d for d in CANONICAL_EVALUATION_DIMENSIONS if d in explicit_dims]
        if valid_dims:
            if explicit_weights:
                w = {d: float(explicit_weights.get(d, 1.0)) for d in valid_dims}
            else:
                w = {d: 1.0 for d in valid_dims}
            return valid_dims, _normalize_weights(w)

    q_lower = (question_text or "").lower()
    asks_purpose = bool(_PURPOSE_QUESTION_RE.search(q_lower))
    asks_edge = bool(_EDGE_CASE_QUESTION_RE.search(q_lower))
    asks_arch = bool(_ARCHITECTURE_QUESTION_RE.search(q_lower))
    asks_decision = bool(_DECISION_QUESTION_RE.search(q_lower))
    asks_impl = bool(_IMPLEMENTATION_QUESTION_RE.search(q_lower))
    is_followup = bool(_FOLLOWUP_RECONCILE_RE.search(q_lower)) or (
        follow_up_type not in (None, "", "none")
    )

    angle_val = (r_angle or "").lower()
    stage_val = (r_stage or "").lower()

    if angle_val in ("error_handling", "concurrency_and_state", "edge_cases"):
        asks_edge = True

    weights: dict[str, float] = {"technical_accuracy": 0.45}

    # Priority 1: Explicit Project Understanding / purpose inquiry (unless code/failure asked)
    if (
        (
            stage_val == "stage_1_project_understanding"
            or angle_val == "purpose_and_value"
            or asks_purpose
        )
        and not asks_impl
        and not asks_edge
        and not is_followup
    ):
        weights = {"technical_accuracy": 0.55, "architectural_clarity": 0.45}
        if asks_edge:
            weights["edge_case_awareness"] = 0.25
        return [d for d in CANONICAL_EVALUATION_DIMENSIONS if d in weights], _normalize_weights(
            weights
        )

    # Priority 2: Follow-up reconciliation / gap resolution
    if is_followup or stage_val == "stage_5_adaptive_follow_ups":
        weights = {"technical_accuracy": 0.55}
        if asks_edge:
            weights["edge_case_awareness"] = 0.30
        if asks_impl:
            weights["implementation_depth"] = 0.35
        if asks_arch or asks_decision or len(weights) == 1:
            weights["architectural_clarity"] = 0.30
        return [d for d in CANONICAL_EVALUATION_DIMENSIONS if d in weights], _normalize_weights(
            weights
        )

    # Priority 3: Engineering Decisions & Trade-offs
    if (
        asks_decision
        or stage_val == "stage_3_engineering_decisions"
        or angle_val
        in (
            "design_rationale",
            "trade_offs_and_limitations",
            "security_and_boundaries",
        )
    ):
        weights = {"technical_accuracy": 0.45, "architectural_clarity": 0.55}
        if asks_impl:
            weights = {
                "technical_accuracy": 0.35,
                "implementation_depth": 0.30,
                "architectural_clarity": 0.35,
            }
        if asks_edge:
            weights["edge_case_awareness"] = 0.30
        return [d for d in CANONICAL_EVALUATION_DIMENSIONS if d in weights], _normalize_weights(
            weights
        )

    # Priority 4: System Architecture (component responsibilities, boundaries, persistence)
    if (
        asks_arch
        or stage_val == "stage_2_system_architecture"
        or angle_val == "architecture_overview"
    ) and not asks_impl:
        weights = {"technical_accuracy": 0.45, "architectural_clarity": 0.55}
        if asks_edge:
            weights["edge_case_awareness"] = 0.30
        return [d for d in CANONICAL_EVALUATION_DIMENSIONS if d in weights], _normalize_weights(
            weights
        )

    # Priority 5: Implementation Investigation
    if (
        asks_impl
        or stage_val == "stage_4_implementation_investigation"
        or angle_val
        in (
            "implementation_mechanics",
            "data_flow",
            "error_handling",
            "concurrency_and_state",
            "edge_cases",
        )
    ):
        weights = {"technical_accuracy": 0.45, "implementation_depth": 0.55}
        if asks_arch:
            weights["architectural_clarity"] = 0.30
        if asks_edge:
            weights["edge_case_awareness"] = 0.30
        return [d for d in CANONICAL_EVALUATION_DIMENSIONS if d in weights], _normalize_weights(
            weights
        )

    # Default balanced question scope (exclude edge cases unless asked)
    weights = {
        "technical_accuracy": 0.40,
        "implementation_depth": 0.30,
        "architectural_clarity": 0.30,
    }
    if asks_edge:
        weights["edge_case_awareness"] = 0.25
    return [d for d in CANONICAL_EVALUATION_DIMENSIONS if d in weights], _normalize_weights(weights)


class ContextChunkRef(BaseModel):
    """Reference to a code chunk used as ground-truth context for a question."""

    file_path: str = Field(..., description="File path within the repository")
    start_line: int | None = Field(default=None, description="Start line number in source")
    end_line: int | None = Field(default=None, description="End line number in source")
    symbol_name: str | None = Field(default=None, description="Function/class name if parsed")
    content: str = Field(..., description="Source code snippet")
    language: str = Field(default="text", description="Programming language")
    score: float = Field(default=0.0, description="Similarity score from RAG retrieval")


class EvaluationRubric(BaseModel):
    """Rubric outlining key points, question intent, and applicable dimensions."""

    criteria: list[str] = Field(default_factory=list, description="List of expected criteria")
    key_points: list[str] = Field(
        default_factory=list, description="Must-mention concepts or symbols"
    )
    max_score: float = Field(default=10.0, description="Maximum achievable score")
    stage: str | None = Field(
        default=None, description="Optional Hybrid methodology stage identifier"
    )
    investigation_angle: str | None = Field(
        default=None, description="Optional investigation angle identifier"
    )
    question_intent: str | None = Field(
        default=None, description="Primary question intent used to scope assessment criteria"
    )
    applicable_dimensions: list[str] | None = Field(
        default=None,
        description="Subset of canonical dimensions genuinely applicable to this question",
    )
    dimension_weights: dict[str, float] | None = Field(
        default=None,
        description="Optional weights per applicable dimension (normalized during scoring)",
    )
    expected_concepts: list[str] = Field(
        default_factory=list,
        description="Conceptual targets distinct from file/symbol references",
    )


class GeneratedQuestion(BaseModel):
    """Structured question output generated by the interview engine."""

    question_text: str = Field(..., description="The interview question presented to candidate")
    topic: str = Field(..., description="Subject or architectural module being tested")
    difficulty: str = Field(
        default="medium", description="Question difficulty: junior, medium, senior"
    )
    question_type: str = Field(
        default="architecture", description="Type: architecture, implementation, follow_up"
    )
    code_references: list[ContextChunkRef] = Field(
        default_factory=list, description="Grounded code citations"
    )
    rubric: EvaluationRubric = Field(
        default_factory=EvaluationRubric, description="Scoring criteria"
    )
    is_follow_up: bool = Field(
        default=False, description="Whether this is a follow-up probing question"
    )
    follow_up_for_turn: int | None = Field(
        default=None, description="Turn index this follow-up relates to"
    )


class AnswerEvaluationResult(BaseModel):
    """Structured evaluation of a candidate's answer across multiple dimensions."""

    technical_accuracy: float = Field(..., ge=0.0, le=10.0, description="Score for correctness")
    codebase_grounding: float = Field(
        ..., ge=0.0, le=10.0, description="Score for referencing actual repo code"
    )
    reasoning_and_depth: float = Field(
        ..., ge=0.0, le=10.0, description="Score for architectural depth and reasoning"
    )
    overall_score: float = Field(..., ge=0.0, le=10.0, description="Aggregate score on 0-10 scale")
    correctness: bool = Field(default=True, description="Whether the answer is fundamentally sound")
    strengths: list[str] = Field(default_factory=list, description="Observed technical strengths")
    weaknesses: list[str] = Field(default_factory=list, description="Observed gaps or inaccuracies")
    feedback: str = Field(..., description="Constructive feedback for candidate")
    suggested_improvements: list[str] = Field(
        default_factory=list, description="Actionable points to improve"
    )
    should_follow_up: bool = Field(
        default=False, description="Whether a follow-up question is warranted"
    )


class FinalReportResult(BaseModel):
    """Comprehensive performance summary generated at interview completion."""

    interview_id: str = Field(..., description="Unique interview identifier")
    repo_id: str = Field(..., description="Canonical repository identifier")
    total_turns: int = Field(..., description="Total completed interview turns")
    average_score: float = Field(..., ge=0.0, le=10.0, description="Mean overall score")
    weak_topics: list[str] = Field(
        default_factory=list, description="Topics requiring practice (< 7.0)"
    )
    strong_topics: list[str] = Field(
        default_factory=list, description="Topics demonstrated proficiency (>= 7.0)"
    )
    summary: str = Field(..., description="Holistic assessment narrative")
    recommendations: list[str] = Field(
        default_factory=list, description="Recommended study areas or exercises"
    )
    completed_at: str = Field(..., description="UTC ISO timestamp of interview completion")
