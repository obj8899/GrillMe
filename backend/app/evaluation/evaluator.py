"""Evaluator abstraction, deterministic fact-checking logic, and mock evaluators for GrillMe."""

import logging
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, Literal

from backend.app.evaluation.models import (
    ClaimCategory,
    ClaimVerdict,
    ClaimVerification,
    DimensionScore,
    DiscrepancyReport,
    DiscrepancySeverity,
    EnhancedEvaluationResult,
    EvaluationDimensions,
    EvidenceCitation,
    ExtractedClaim,
)
from backend.app.interview.engine.models import (
    ContextChunkRef,
    EvaluationRubric,
    GeneratedQuestion,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# General Knowledge & Deterministic Pattern Registries
# ---------------------------------------------------------------------------
# Standard concepts that represent industry-standard engineering knowledge
# and should not be penalized or flagged as ungrounded when repository code
# does not explicitly define them.
GENERAL_KNOWLEDGE_TERMS: set[str] = {
    "http",
    "https",
    "rest",
    "restful",
    "acid",
    "wal",
    "write-ahead logging",
    "crud",
    "json",
    "jwt",
    "oauth",
    "dry",
    "solid",
    "mvc",
    "singleton",
    "factory",
    "dependency injection",
    "o(1)",
    "o(n)",
    "o(log n)",
    "o(n log n)",
    "b-tree",
    "hash table",
    "status code",
    "404",
    "200",
    "500",
}

# Known architectural contrasts used for deterministic contradiction checks in tests.
# Maps asserted technology/behavior -> contradicting keywords in repository code.
KNOWN_CONTRADICTIONS: dict[str, dict[str, str]] = {
    "redis": {
        "sqlite": "uses local SQLite for persistence rather than an external Redis store",
        "chroma": "uses ChromaDB rather than Redis",
    },
    "milvus": {
        "chroma": "uses local embedded ChromaDB rather than an external Milvus cluster",
    },
    "pinecone": {
        "chroma": "uses local embedded ChromaDB rather than cloud Pinecone",
    },
    "postgres": {
        "sqlite": "uses SQLite with WAL journal mode rather than PostgreSQL",
    },
    "synchronous": {
        "async": "uses coroutines (async/await) rather than synchronous blocking calls",
    },
}


def normalize_context_chunks(
    chunks: Sequence[ContextChunkRef | dict[str, Any] | Any] | None,
) -> list[ContextChunkRef]:
    """Normalize input chunk collections into strongly-typed ContextChunkRef models."""
    if not chunks:
        return []

    normalized: list[ContextChunkRef] = []
    for c in chunks:
        if isinstance(c, ContextChunkRef):
            normalized.append(c)
        elif hasattr(c, "file_path") and hasattr(c, "content"):
            try:
                normalized.append(
                    ContextChunkRef(
                        file_path=str(getattr(c, "file_path", "unknown")),
                        start_line=getattr(c, "start_line", None),
                        end_line=getattr(c, "end_line", None),
                        symbol_name=getattr(c, "symbol_name", None),
                        content=str(getattr(c, "content", "")),
                        language=str(getattr(c, "language", "text")),
                        score=float(getattr(c, "score", 0.0)),
                    )
                )
            except Exception:
                continue
        elif isinstance(c, dict):
            try:
                normalized.append(
                    ContextChunkRef(
                        file_path=str(c.get("file_path", "unknown")),
                        start_line=c.get("start_line"),
                        end_line=c.get("end_line"),
                        symbol_name=c.get("symbol_name"),
                        content=str(c.get("content", "")),
                        language=str(c.get("language", "text")),
                        score=float(c.get("score", 0.0)),
                    )
                )
            except Exception:
                continue
    return normalized


def extract_deterministic_claims(candidate_answer: str) -> list[ExtractedClaim]:
    """Deconstruct a candidate answer into atomic testable assertions.

    Deterministic heuristic implementation for offline verification:
    Splits text on sentence boundaries and categorizes claims using technical keywords.
    """
    cleaned = (candidate_answer or "").strip()
    if not cleaned:
        return []

    # Split into sentences / statements
    import re

    raw_sentences = re.split(r"(?<=[.!?])\s+|\n+", cleaned)
    claims: list[ExtractedClaim] = []

    for idx, sentence in enumerate(raw_sentences, 1):
        s = sentence.strip()
        if len(s) < 10:
            continue

        lower = s.lower()

        # Categorize statement
        if any(w in lower for w in ("architecture", "pattern", "layer", "module", "decouple")):
            cat = ClaimCategory.ARCHITECTURE
        elif any(w in lower for w in ("error", "exception", "try", "catch", "raise", "fail")):
            cat = ClaimCategory.ERROR_HANDLING
        elif any(
            w in lower
            for w in (
                "sqlite",
                "fastapi",
                "chroma",
                "redis",
                "postgres",
                "milvus",
                "pinecone",
                "library",
                "package",
                "dependency",
            )
        ):
            cat = ClaimCategory.DEPENDENCY
        elif any(w in lower for w in ("stream", "flow", "state", "pipeline", "checkpoint")):
            cat = ClaimCategory.DATA_FLOW
        elif any(term in lower for term in GENERAL_KNOWLEDGE_TERMS):
            cat = ClaimCategory.GENERAL_CONCEPT
        else:
            cat = ClaimCategory.IMPLEMENTATION

        claims.append(
            ExtractedClaim(
                claim_id=f"c{idx}",
                statement=s,
                category=cat,
                quote=s[:100],
            )
        )

    return claims


# ---------------------------------------------------------------------------
# Evaluator Abstraction
# ---------------------------------------------------------------------------
class BaseEvaluator(ABC):
    """Abstract base class for answer evaluation and evidence-based fact-checking."""

    @abstractmethod
    def evaluate(
        self,
        question: str | GeneratedQuestion,
        candidate_answer: str,
        context_chunks: Sequence[ContextChunkRef | dict[str, Any]] | None,
        rubric: EvaluationRubric | dict[str, Any] | None = None,
        claims: list[ExtractedClaim] | None = None,
    ) -> EnhancedEvaluationResult:
        """Evaluate a candidate's answer against repository evidence and rubric criteria.

        Args:
            question: The interview question text or GeneratedQuestion model.
            candidate_answer: The candidate's technical response.
            context_chunks: Ground-truth code chunks from the repository.
            rubric: Optional scoring rubric and key criteria.
            claims: Optional pre-extracted claims to evaluate.

        Returns:
            EnhancedEvaluationResult containing claim verifications, discrepancies,
            4-dimension rubric scores, and backward-compatible overall metrics.
        """


# ---------------------------------------------------------------------------
# FactCheckingEvaluator (Deterministic Engine)
# ---------------------------------------------------------------------------
class FactCheckingEvaluator(BaseEvaluator):
    """Deterministic fact-checking evaluator comparing claims against supplied repository chunks.

    DESIGN & LIMITATIONS:
    - Verifies candidate claims strictly using supplied context chunks without external LLMs.
    - Matches file paths, symbols, and architectural patterns present in the code evidence.
    - Never invents file paths, line numbers, or code snippets.
    - Claims without matching evidence are marked UNVERIFIED_INSUFFICIENT_EVIDENCE rather than
      false or contradicted, preventing false-negative penalties.
    - Contradictions are detected only when evidence explicitly refutes an asserted technology
      or mechanics, producing a DiscrepancyReport with exact citations.
    """

    def evaluate(
        self,
        question: str | GeneratedQuestion,
        candidate_answer: str,
        context_chunks: Sequence[ContextChunkRef | dict[str, Any]] | None,
        rubric: EvaluationRubric | dict[str, Any] | None = None,
        claims: list[ExtractedClaim] | None = None,
    ) -> EnhancedEvaluationResult:
        """Deterministically evaluate the candidate answer against repository evidence."""
        cleaned_answer = (candidate_answer or "").strip()
        if not cleaned_answer:
            return self._build_empty_answer_result()

        normalized_chunks = normalize_context_chunks(context_chunks)

        # Use provided claims or extract deterministically
        active_claims = (
            claims if claims is not None else extract_deterministic_claims(cleaned_answer)
        )

        verifications: list[ClaimVerification] = []
        discrepancies: list[DiscrepancyReport] = []

        for claim in active_claims:
            verification, discrepancy = self._verify_single_claim(claim, normalized_chunks)
            verifications.append(verification)
            if discrepancy is not None:
                discrepancies.append(discrepancy)

        # Compute dimension scores
        dimensions = self._score_dimensions(cleaned_answer, active_claims, verifications, rubric)

        # Synthesize qualitative feedback and strengths/weaknesses
        strengths, weaknesses, feedback, suggestions = self._synthesize_feedback(
            cleaned_answer, verifications, discrepancies, dimensions
        )

        # Follow-up is warranted if there are explicit discrepancies against repository code,
        # or if candidate statements were directly contradicted.
        # Insufficient repository evidence alone does NOT trigger a follow-up.
        should_follow_up = (
            len(discrepancies) > 0
            or any(v.verdict == ClaimVerdict.CONTRADICTED for v in verifications)
            or dimensions.technical_accuracy.score < 3.0
        )

        # Grounding requires genuine evidence corroboration: at least one claim must
        # be explicitly supported by repository code, with zero detected discrepancies.
        has_supported_claim = any(v.verdict == ClaimVerdict.SUPPORTED for v in verifications)
        grounded_in_evidence = bool(
            normalized_chunks and has_supported_claim and len(discrepancies) == 0
        )

        # Confidence heuristic: Reflects the evaluator's assessment confidence based on
        # evidence availability rather than a statistically calibrated probability.
        # - 1.0: Repository evidence directly corroborates or refutes candidate claims.
        # - 0.7: Context chunks were retrieved, but claims remained unverified.
        # - 0.5: No repository context was available.
        has_evidence_backed_verdict = any(
            v.verdict in (ClaimVerdict.SUPPORTED, ClaimVerdict.CONTRADICTED)
            for v in verifications
        )
        if not normalized_chunks:
            confidence_score = 0.5
        elif has_evidence_backed_verdict:
            confidence_score = 1.0
        else:
            confidence_score = 0.7

        return EnhancedEvaluationResult(
            feedback=feedback,
            correctness=(len(discrepancies) == 0 and dimensions.average_score() >= 3.0),
            strengths=strengths,
            weaknesses=weaknesses,
            suggested_improvements=suggestions,
            should_follow_up=should_follow_up,
            dimensions=dimensions,
            claims=active_claims,
            verifications=verifications,
            discrepancies=discrepancies,
            grounded_in_evidence=grounded_in_evidence,
            confidence_score=confidence_score,
        )

    def _verify_single_claim(
        self,
        claim: ExtractedClaim,
        context_chunks: list[ContextChunkRef],
    ) -> tuple[ClaimVerification, DiscrepancyReport | None]:
        """Verify an individual claim against the supplied context chunks.

        Order of evaluation:
        1. Check if repository evidence was supplied at all.
        2. Check for explicit contradictions against known architecture.
        3. Check for corroborating evidence in repository context chunks.
        4. If uncorroborated, check if claim represents general knowledge.
        5. Fallback to unverified due to insufficient evidence.
        """
        claim_lower = claim.statement.lower()

        # If no repository evidence was provided at all
        if not context_chunks:
            if claim.category == ClaimCategory.GENERAL_CONCEPT or any(
                term in claim_lower for term in GENERAL_KNOWLEDGE_TERMS
            ):
                return (
                    ClaimVerification(
                        claim_id=claim.claim_id,
                        verdict=ClaimVerdict.GENERAL_KNOWLEDGE,
                        reasoning=(
                            "Claim asserts general software engineering or computer science "
                            "knowledge not specific to this repository."
                        ),
                        citations=[],
                    ),
                    None,
                )
            return (
                ClaimVerification(
                    claim_id=claim.claim_id,
                    verdict=ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE,
                    reasoning="No repository evidence was provided to verify this claim.",
                    citations=[],
                ),
                None,
            )

        # Step 1: Check for explicit contradictions against known architecture
        for asserted_tech, contradictions in KNOWN_CONTRADICTIONS.items():
            if asserted_tech in claim_lower:
                for actual_key, reason_desc in contradictions.items():
                    for chunk in context_chunks:
                        chunk_lower = (chunk.content + " " + chunk.file_path).lower()
                        if actual_key in chunk_lower:
                            citation = EvidenceCitation.from_context_chunk(chunk)
                            disc = DiscrepancyReport(
                                discrepancy_id=f"disc_{claim.claim_id}",
                                claim_id=claim.claim_id,
                                claimed_assertion=claim.statement,
                                actual_codebase_behavior=f"In `{chunk.file_path}`, {reason_desc}.",
                                severity=DiscrepancySeverity.CRITICAL,
                                evidence_citations=[citation],
                                explanation=(
                                    f"Candidate claimed {asserted_tech.upper()} but code "
                                    f"in `{chunk.file_path}` {reason_desc}."
                                ),
                            )
                            verif = ClaimVerification(
                                claim_id=claim.claim_id,
                                verdict=ClaimVerdict.CONTRADICTED,
                                reasoning=disc.explanation,
                                citations=[citation],
                                contradiction_detail=disc.explanation,
                            )
                            return verif, disc

        # Step 2: Search for corroborating evidence in context chunks
        corroborating_chunks: list[ContextChunkRef] = []
        for chunk in context_chunks:
            # Check symbol matching
            if chunk.symbol_name and chunk.symbol_name.lower() in claim_lower:
                corroborating_chunks.append(chunk)
                continue

            # Check file path matching (full or basename)
            file_basename = chunk.file_path.split("/")[-1].split(".")[0].lower()
            if (
                chunk.file_path.lower() in claim_lower
                or (len(file_basename) > 3 and file_basename in claim_lower)
            ):
                corroborating_chunks.append(chunk)
                continue

            # Check significant keywords in content
            words = [
                w
                for w in claim_lower.replace(".", " ").replace(",", " ").split()
                if len(w) > 3
                and w
                not in (
                    "about",
                    "their",
                    "there",
                    "which",
                    "would",
                    "could",
                    "using",
                    "under",
                    "where",
                    "uses",
                    "with",
                    "mode",
                )
            ]
            matches = sum(1 for w in words if w in chunk.content.lower())
            if matches >= 2:
                corroborating_chunks.append(chunk)

        if corroborating_chunks:
            citations = [EvidenceCitation.from_context_chunk(c) for c in corroborating_chunks[:2]]
            first_chunk = corroborating_chunks[0]
            sym_text = f" in symbol `{first_chunk.symbol_name}`" if first_chunk.symbol_name else ""
            return (
                ClaimVerification(
                    claim_id=claim.claim_id,
                    verdict=ClaimVerdict.SUPPORTED,
                    reasoning=(
                        f"Corroborated by repository code in `{first_chunk.file_path}`"
                        f"{sym_text}."
                    ),
                    citations=citations,
                ),
                None,
            )

        # Step 3: Check if uncorroborated claim is general knowledge
        if claim.category == ClaimCategory.GENERAL_CONCEPT or any(
            term in claim_lower for term in GENERAL_KNOWLEDGE_TERMS
        ):
            return (
                ClaimVerification(
                    claim_id=claim.claim_id,
                    verdict=ClaimVerdict.GENERAL_KNOWLEDGE,
                    reasoning=(
                        "Claim asserts general software engineering or computer science "
                        "knowledge not specific to this repository."
                    ),
                    citations=[],
                ),
                None,
            )

        # Step 4: Insufficient evidence fallback (never assume false)
        return (
            ClaimVerification(
                claim_id=claim.claim_id,
                verdict=ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE,
                reasoning=(
                    "Supplied repository context chunks do not contain code discussing "
                    f"'{claim.statement}'. Evidence is insufficient to corroborate or refute."
                ),
                citations=[],
            ),
            None,
        )

    def _score_dimensions(
        self,
        answer: str,
        claims: list[ExtractedClaim],
        verifications: list[ClaimVerification],
        rubric: EvaluationRubric | dict[str, Any] | None,
    ) -> EvaluationDimensions:
        """Compute the 4-dimension rubric scores on 1.0-5.0 scale."""
        answer_lower = answer.lower()

        supported = [v for v in verifications if v.verdict == ClaimVerdict.SUPPORTED]
        contradicted = [v for v in verifications if v.verdict == ClaimVerdict.CONTRADICTED]
        general = [v for v in verifications if v.verdict == ClaimVerdict.GENERAL_KNOWLEDGE]

        # 1. Technical Accuracy (1.0 - 5.0)
        if contradicted:
            acc_score = max(1.0, 3.0 - (len(contradicted) * 1.0))
            acc_rationale = (
                f"Candidate asserted {len(contradicted)} claim(s) directly contradicted by code."
            )
            acc_strengths = ["Identified some relevant concepts."] if supported else []
            acc_gaps = [c.reasoning for c in contradicted]
        elif supported:
            acc_score = 4.5 if len(supported) >= 2 else 4.0
            acc_rationale = "Candidate statements accurately align with repository code."
            acc_strengths = ["Factual claims verified by codebase evidence."]
            acc_gaps = []
        elif general:
            acc_score = 4.0
            acc_rationale = "General technical knowledge is sound."
            acc_strengths = ["Accurate understanding of general software principles."]
            acc_gaps = ["Did not ground claims in concrete repository code."]
        else:
            # Insufficient evidence: neutral score, not penalized as an inaccuracy
            acc_score = 3.5
            acc_rationale = "Claims could not be verified against available code snippets."
            acc_strengths = []
            acc_gaps = ["Evidence in context chunks was insufficient to corroborate."]

        # 2. Implementation Depth (1.0 - 5.0)
        has_mechanics = any(
            w in answer_lower
            for w in (
                "function",
                "method",
                "class",
                "variable",
                "loop",
                "state",
                "parameter",
                "return",
            )
        )
        is_lengthy = len(answer) > 150
        if is_lengthy and has_mechanics and supported:
            depth_score = 4.5
            depth_rationale = "Provided detailed implementation mechanics and concrete code flow."
            depth_strengths = ["Nuanced explanation of implementation mechanics."]
            depth_gaps = []
        elif supported or has_mechanics:
            depth_score = 3.5
            depth_rationale = "Adequate implementation depth covering primary components."
            depth_strengths = ["References concrete component operations."]
            depth_gaps = ["Could elaborate further on internal state transitions."]
        else:
            depth_score = 2.0
            depth_rationale = "Answer is relatively high-level or superficial."
            depth_strengths = []
            depth_gaps = ["Lacks concrete implementation details or function references."]

        # 3. Architectural Clarity (1.0 - 5.0)
        has_arch = any(
            w in answer_lower
            for w in (
                "decouple",
                "isolate",
                "boundary",
                "interface",
                "layer",
                "modularity",
                "trade-off",
            )
        )
        if contradicted:
            arch_score = 2.0
            arch_rationale = (
                "Architectural understanding is undermined by contradictory assertions."
            )
            arch_strengths = []
            arch_gaps = ["System boundaries or dependencies were inaccurately stated."]
        elif has_arch:
            arch_score = 4.5
            arch_rationale = "Clean, coherent breakdown of system boundaries and trade-offs."
            arch_strengths = ["Articulated component decoupling and modularity clearly."]
            arch_gaps = []
        else:
            arch_score = 3.5
            arch_rationale = "Clear conceptual explanation of system components."
            arch_strengths = ["Logical progression of ideas."]
            arch_gaps = ["Could discuss architectural trade-offs more explicitly."]

        # 4. Edge Case Awareness (1.0 - 5.0)
        has_edge = any(
            w in answer_lower
            for w in (
                "timeout",
                "exception",
                "retry",
                "failure",
                "error",
                "invalid",
                "fallback",
                "boundary",
                "race condition",
                "deadlock",
            )
        )
        if has_edge:
            edge_score = 4.0
            edge_rationale = "Discusses potential failure modes and error recovery."
            edge_strengths = ["Considered defensive error handling or invalid conditions."]
            edge_gaps = []
        else:
            edge_score = 2.5
            edge_rationale = "Focused purely on happy path; edge cases not addressed."
            edge_strengths = []
            edge_gaps = ["Did not discuss error handling, timeouts, or invalid inputs."]

        return EvaluationDimensions(
            technical_accuracy=DimensionScore(
                score=acc_score,
                rationale=acc_rationale,
                strengths=acc_strengths,
                gaps=acc_gaps,
            ),
            implementation_depth=DimensionScore(
                score=depth_score,
                rationale=depth_rationale,
                strengths=depth_strengths,
                gaps=depth_gaps,
            ),
            architectural_clarity=DimensionScore(
                score=arch_score,
                rationale=arch_rationale,
                strengths=arch_strengths,
                gaps=arch_gaps,
            ),
            edge_case_awareness=DimensionScore(
                score=edge_score,
                rationale=edge_rationale,
                strengths=edge_strengths,
                gaps=edge_gaps,
            ),
        )

    def _synthesize_feedback(
        self,
        answer: str,
        verifications: list[ClaimVerification],
        discrepancies: list[DiscrepancyReport],
        dimensions: EvaluationDimensions,
    ) -> tuple[list[str], list[str], str, list[str]]:
        """Compile feedback narrative, strengths, weaknesses, and suggestions."""
        strengths: list[str] = []
        weaknesses: list[str] = []
        suggestions: list[str] = []

        for d in (
            dimensions.technical_accuracy,
            dimensions.implementation_depth,
            dimensions.architectural_clarity,
            dimensions.edge_case_awareness,
        ):
            strengths.extend(d.strengths)
            weaknesses.extend(d.gaps)

        if discrepancies:
            for disc in discrepancies:
                weaknesses.append(f"Contradiction: {disc.explanation}")
                suggestions.append(f"Review `{disc.claimed_assertion}` vs actual code behavior.")

        if dimensions.edge_case_awareness.score < 3.5:
            suggestions.append("Discuss error states, invalid inputs, and defensive fallbacks.")

        if dimensions.implementation_depth.score < 3.5:
            suggestions.append("Reference concrete functions, parameters, or data structures.")

        if discrepancies:
            feedback = (
                f"Your explanation demonstrated familiarity with the domain, but contained "
                f"{len(discrepancies)} factual discrepancy with the repository code: "
                f"{discrepancies[0].explanation}"
            )
        elif dimensions.average_score() >= 4.0:
            feedback = (
                "Excellent technical response. Demonstrates strong codebase familiarity, "
                "precise architectural terminology, and sound technical reasoning."
            )
        else:
            feedback = (
                "Solid conceptual answer. To improve, connect your assertions more directly "
                "to the concrete repository implementation and address non-trivial edge cases."
            )

        return (
            list(dict.fromkeys(strengths)),
            list(dict.fromkeys(weaknesses)),
            feedback,
            list(dict.fromkeys(suggestions)),
        )

    def _build_empty_answer_result(self) -> EnhancedEvaluationResult:
        """Construct a deterministic evaluation result for empty or whitespace answers."""
        dims = EvaluationDimensions(
            technical_accuracy=DimensionScore(
                score=1.0,
                rationale="Candidate provided no response or whitespace.",
                strengths=[],
                gaps=["Empty answer."],
            ),
            implementation_depth=DimensionScore(
                score=1.0,
                rationale="No implementation content.",
                strengths=[],
                gaps=["No code detail."],
            ),
            architectural_clarity=DimensionScore(
                score=1.0,
                rationale="No architectural content.",
                strengths=[],
                gaps=["No structure."],
            ),
            edge_case_awareness=DimensionScore(
                score=1.0,
                rationale="No edge case content.",
                strengths=[],
                gaps=["No error handling."],
            ),
        )
        return EnhancedEvaluationResult(
            feedback="No answer was provided. Unable to evaluate technical competency.",
            correctness=False,
            strengths=[],
            weaknesses=["No answer submitted."],
            suggested_improvements=["Provide an explanation of the requested component."],
            should_follow_up=True,
            dimensions=dims,
            claims=[],
            verifications=[],
            discrepancies=[],
            grounded_in_evidence=False,
            confidence_score=1.0,
        )


# ---------------------------------------------------------------------------
# MockEvaluator (Test Simulation Harness)
# ---------------------------------------------------------------------------
class MockEvaluator(BaseEvaluator):
    """Deterministic simulation harness for unit tests, offline benchmarks, and CI pipelines.

    LIMITATIONS & SCOPE:
    - This is NOT a production LLM evaluator. It simulates reproducible assessment scenarios
      ('accurate', 'contradicted', 'insufficient_evidence', 'general_knowledge',
      'partially_correct') to verify downstream pipeline logic, state machines, and API endpoints.
    - Does not perform deep semantic parsing of unscripted natural language answers.
    """

    def __init__(
        self,
        scenario: Literal[
            "auto",
            "accurate",
            "contradicted",
            "insufficient_evidence",
            "general_knowledge",
            "partially_correct",
        ] = "auto",
        confidence: float = 1.0,
    ) -> None:
        self.scenario = scenario
        self.confidence = confidence
        self._fallback_evaluator = FactCheckingEvaluator()

    def evaluate(
        self,
        question: str | GeneratedQuestion,
        candidate_answer: str,
        context_chunks: Sequence[ContextChunkRef | dict[str, Any]] | None,
        rubric: EvaluationRubric | dict[str, Any] | None = None,
        claims: list[ExtractedClaim] | None = None,
    ) -> EnhancedEvaluationResult:
        """Execute simulated evaluation based on the configured test scenario."""
        cleaned_answer = (candidate_answer or "").strip()
        if not cleaned_answer:
            return self._fallback_evaluator.evaluate(
                question, candidate_answer, context_chunks, rubric, claims
            )

        if self.scenario == "auto":
            return self._fallback_evaluator.evaluate(
                question, candidate_answer, context_chunks, rubric, claims
            )

        normalized_chunks = normalize_context_chunks(context_chunks)

        if self.scenario == "accurate":
            return self._mock_accurate_scenario(cleaned_answer, normalized_chunks, claims)
        elif self.scenario == "contradicted":
            return self._mock_contradicted_scenario(cleaned_answer, normalized_chunks, claims)
        elif self.scenario == "insufficient_evidence":
            return self._mock_insufficient_scenario(cleaned_answer, normalized_chunks, claims)
        elif self.scenario == "general_knowledge":
            return self._mock_general_knowledge_scenario(cleaned_answer, claims)
        elif self.scenario == "partially_correct":
            return self._mock_partially_correct_scenario(cleaned_answer, normalized_chunks, claims)
        else:
            return self._fallback_evaluator.evaluate(
                question, candidate_answer, context_chunks, rubric, claims
            )

    def _mock_accurate_scenario(
        self,
        answer: str,
        chunks: list[ContextChunkRef],
        claims: list[ExtractedClaim] | None,
    ) -> EnhancedEvaluationResult:
        active_claims = claims or [
            ExtractedClaim(
                claim_id="c1",
                statement="Repository uses SQLite with WAL mode for checkpoints.",
                category=ClaimCategory.IMPLEMENTATION,
                quote=answer[:60],
            )
        ]
        citations = [EvidenceCitation.from_context_chunk(c) for c in chunks[:1]] if chunks else []
        verifs = [
            ClaimVerification(
                claim_id=c.claim_id,
                verdict=ClaimVerdict.SUPPORTED,
                reasoning="Accurate technical assertion corroborated by repository evidence.",
                citations=citations,
            )
            for c in active_claims
        ]
        dims = EvaluationDimensions(
            technical_accuracy=DimensionScore(
                score=4.5,
                rationale="Factual statements corroborated by codebase evidence.",
                strengths=["High technical fidelity to repository code."],
            ),
            implementation_depth=DimensionScore(
                score=4.0,
                rationale="Clear explanation of concrete mechanics.",
                strengths=["Explains underlying state persistence."],
            ),
            architectural_clarity=DimensionScore(
                score=4.5,
                rationale="Well-structured architectural description.",
                strengths=["Clear boundary definitions."],
            ),
            edge_case_awareness=DimensionScore(
                score=3.5,
                rationale="Basic error handling addressed.",
                strengths=["Acknowledges persistence locks."],
            ),
        )
        return EnhancedEvaluationResult(
            feedback="Accurate, well-grounded technical answer.",
            correctness=True,
            strengths=["Grounded in codebase", "Clear architecture"],
            weaknesses=[],
            suggested_improvements=["Discuss high-concurrency contention under heavy load."],
            should_follow_up=False,
            dimensions=dims,
            claims=active_claims,
            verifications=verifs,
            discrepancies=[],
            grounded_in_evidence=True,
            confidence_score=self.confidence,
        )

    def _mock_contradicted_scenario(
        self,
        answer: str,
        chunks: list[ContextChunkRef],
        claims: list[ExtractedClaim] | None,
    ) -> EnhancedEvaluationResult:
        active_claims = claims or [
            ExtractedClaim(
                claim_id="c1",
                statement="Repository uses Redis for session storage and caching.",
                category=ClaimCategory.DEPENDENCY,
                quote="we use Redis for caching",
            )
        ]
        citations = [EvidenceCitation.from_context_chunk(c) for c in chunks[:1]] if chunks else []
        discrepancy = DiscrepancyReport(
            discrepancy_id="disc_1",
            claim_id="c1",
            claimed_assertion="Repository uses Redis for session storage.",
            actual_codebase_behavior="Repository uses local SQLite checkpointer.",
            severity=DiscrepancySeverity.CRITICAL,
            evidence_citations=citations,
            explanation="Candidate asserted Redis, but code uses SQLite checkpoints.",
        )
        verifs = [
            ClaimVerification(
                claim_id="c1",
                verdict=ClaimVerdict.CONTRADICTED,
                reasoning=discrepancy.explanation,
                citations=citations,
                contradiction_detail=discrepancy.explanation,
            )
        ]
        dims = EvaluationDimensions(
            technical_accuracy=DimensionScore(
                score=1.5,
                rationale="Candidate asserted non-existent Redis dependency contradicted by code.",
                gaps=["Contradicted by repository persistence implementation."],
            ),
            implementation_depth=DimensionScore(
                score=2.0,
                rationale="Mechanics based on inaccurate dependency assumption.",
                gaps=["Inaccurate component dependency."],
            ),
            architectural_clarity=DimensionScore(
                score=2.0,
                rationale="Architectural description conflicts with codebase reality.",
                gaps=["Inaccurate architectural state flow."],
            ),
            edge_case_awareness=DimensionScore(
                score=2.0,
                rationale="Did not accurately address SQLite edge cases.",
                gaps=["Omitted concurrency locking."],
            ),
        )
        return EnhancedEvaluationResult(
            feedback="Answer contains a critical contradiction against the codebase: "
            + discrepancy.explanation,
            correctness=False,
            strengths=["Articulate delivery"],
            weaknesses=["Claimed Redis when repository uses SQLite"],
            suggested_improvements=["Review persistence architecture in checkpointer module."],
            should_follow_up=True,
            dimensions=dims,
            claims=active_claims,
            verifications=verifs,
            discrepancies=[discrepancy],
            grounded_in_evidence=False,
            confidence_score=self.confidence,
        )

    def _mock_insufficient_scenario(
        self,
        answer: str,
        chunks: list[ContextChunkRef],
        claims: list[ExtractedClaim] | None,
    ) -> EnhancedEvaluationResult:
        active_claims = claims or [
            ExtractedClaim(
                claim_id="c1",
                statement="The custom billing pipeline uses Stripe webhooks.",
                category=ClaimCategory.DEPENDENCY,
            )
        ]
        verifs = [
            ClaimVerification(
                claim_id=c.claim_id,
                verdict=ClaimVerdict.UNVERIFIED_INSUFFICIENT_EVIDENCE,
                reasoning="Supplied context snippets contain no references to billing or Stripe.",
                citations=[],
            )
            for c in active_claims
        ]
        dims = EvaluationDimensions(
            technical_accuracy=DimensionScore(
                score=3.0,
                rationale="Cannot verify billing claims against provided snippets.",
                gaps=["Evidence insufficient to verify."],
            ),
            implementation_depth=DimensionScore(
                score=3.0,
                rationale="Plausible explanation but unverified.",
            ),
            architectural_clarity=DimensionScore(
                score=3.5,
                rationale="Reasonably articulated concepts.",
            ),
            edge_case_awareness=DimensionScore(
                score=3.0,
                rationale="Standard webhook retry mentioned.",
            ),
        )
        return EnhancedEvaluationResult(
            feedback="Explanation seems plausible, but repository evidence was insufficient "
            "to verify the claimed billing implementation.",
            correctness=True,
            strengths=["Clear conceptual explanation"],
            weaknesses=["Unable to verify against provided code chunks"],
            suggested_improvements=["Cite specific repository files or methods."],
            should_follow_up=False,
            dimensions=dims,
            claims=active_claims,
            verifications=verifs,
            discrepancies=[],  # Crucial: no discrepancy for insufficient evidence
            grounded_in_evidence=False,
            confidence_score=self.confidence,
        )

    def _mock_general_knowledge_scenario(
        self,
        answer: str,
        claims: list[ExtractedClaim] | None,
    ) -> EnhancedEvaluationResult:
        active_claims = claims or [
            ExtractedClaim(
                claim_id="c1",
                statement="HTTP 404 indicates resource not found in REST APIs.",
                category=ClaimCategory.GENERAL_CONCEPT,
            )
        ]
        verifs = [
            ClaimVerification(
                claim_id=c.claim_id,
                verdict=ClaimVerdict.GENERAL_KNOWLEDGE,
                reasoning="Standard HTTP specification fact; not specific to this repository.",
                citations=[],
            )
            for c in active_claims
        ]
        dims = EvaluationDimensions(
            technical_accuracy=DimensionScore(
                score=4.0,
                rationale="Accurate general computer science / HTTP specification fact.",
                strengths=["Sound understanding of standard protocols."],
            ),
            implementation_depth=DimensionScore(
                score=3.0,
                rationale="High-level protocol description.",
            ),
            architectural_clarity=DimensionScore(
                score=3.5,
                rationale="Clear explanation of standard conventions.",
            ),
            edge_case_awareness=DimensionScore(
                score=3.0,
                rationale="Identifies standard error status.",
            ),
        )
        return EnhancedEvaluationResult(
            feedback="Accurate general technical concept. No repository-specific code was cited.",
            correctness=True,
            strengths=["Solid general software engineering knowledge"],
            weaknesses=["Did not reference specific repository implementation"],
            suggested_improvements=["Tie general concepts to repository source code."],
            should_follow_up=False,
            dimensions=dims,
            claims=active_claims,
            verifications=verifs,
            discrepancies=[],
            grounded_in_evidence=True,
            confidence_score=self.confidence,
        )

    def _mock_partially_correct_scenario(
        self,
        answer: str,
        chunks: list[ContextChunkRef],
        claims: list[ExtractedClaim] | None,
    ) -> EnhancedEvaluationResult:
        citations = [EvidenceCitation.from_context_chunk(c) for c in chunks[:1]] if chunks else []
        c1 = ExtractedClaim(
            claim_id="c1",
            statement="The application uses FastAPI for routing.",
            category=ClaimCategory.DEPENDENCY,
        )
        c2 = ExtractedClaim(
            claim_id="c2",
            statement="It uses Redis cluster for all database persistence.",
            category=ClaimCategory.DEPENDENCY,
        )
        active_claims = claims or [c1, c2]

        v1 = ClaimVerification(
            claim_id="c1",
            verdict=ClaimVerdict.SUPPORTED,
            reasoning="FastAPI routing corroborated by code evidence.",
            citations=citations,
        )
        disc = DiscrepancyReport(
            discrepancy_id="disc_1",
            claim_id="c2",
            claimed_assertion="Uses Redis cluster for all database persistence.",
            actual_codebase_behavior="Uses SQLite for persistence.",
            severity=DiscrepancySeverity.CRITICAL,
            evidence_citations=citations,
            explanation="Claimed Redis for persistence, but codebase uses SQLite.",
        )
        v2 = ClaimVerification(
            claim_id="c2",
            verdict=ClaimVerdict.CONTRADICTED,
            reasoning=disc.explanation,
            citations=citations,
            contradiction_detail=disc.explanation,
        )
        dims = EvaluationDimensions(
            technical_accuracy=DimensionScore(
                score=2.5,
                rationale="Correct about FastAPI, but contradicted on Redis persistence.",
                strengths=["Accurate about web framework."],
                gaps=["Contradicted on database engine."],
            ),
            implementation_depth=DimensionScore(
                score=3.0,
                rationale="Adequate framework detail.",
            ),
            architectural_clarity=DimensionScore(
                score=3.0,
                rationale="Mixed clarity due to incorrect persistence engine.",
            ),
            edge_case_awareness=DimensionScore(
                score=2.5,
                rationale="Did not cover persistence edge cases.",
            ),
        )
        return EnhancedEvaluationResult(
            feedback="Partially correct: accurately noted FastAPI routing, but contradicted "
            "on database persistence (code uses SQLite, not Redis).",
            correctness=False,
            strengths=["Correct framework identification"],
            weaknesses=["Contradiction regarding database layer"],
            suggested_improvements=["Clarify state persistence mechanics in checkpointer."],
            should_follow_up=True,
            dimensions=dims,
            claims=active_claims,
            verifications=[v1, v2],
            discrepancies=[disc],
            grounded_in_evidence=False,
            confidence_score=self.confidence,
        )
