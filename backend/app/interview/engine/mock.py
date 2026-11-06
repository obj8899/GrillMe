"""Deterministic mock interview engine for offline development and test suites."""

from backend.app.interview.engine.base import BaseInterviewEngine
from backend.app.interview.engine.models import (
    AnswerEvaluationResult,
    ContextChunkRef,
    EvaluationRubric,
    FinalReportResult,
    GeneratedQuestion,
)
from backend.app.interview.exceptions import InvalidAnswerError
from backend.app.interview.state import InterviewTurn, now_iso


class MockInterviewEngine(BaseInterviewEngine):
    """Deterministic, offline interview engine producing grounded questions and rubric scores."""

    def generate_question(
        self,
        repo_id: str,
        topic: str,
        turn_index: int,
        context_chunks: list[ContextChunkRef],
        previous_questions: list[str],
        difficulty: str = "medium",
        is_follow_up: bool = False,
        previous_answer: str | None = None,
        previous_evaluation: AnswerEvaluationResult | None = None,
    ) -> GeneratedQuestion:
        """Generate a deterministic technical question grounded in retrieved code."""
        rubric_criteria: list[str] = []
        rubric_key_points: list[str] = []

        if is_follow_up:
            rubric_criteria = [
                f"Explanation of error boundaries in {topic}",
                "Identification of failure modes and exceptions",
                "Defensive coding practices",
            ]
            rubric_key_points = ["error handling", "edge cases", "resilience"]

            # Adapt follow-up to factual discrepancies or gaps in previous evaluation
            discrepancies = getattr(previous_evaluation, "discrepancies", None)
            if discrepancies:
                disc = discrepancies[0]
                claimed = disc.claimed_assertion
                citation_fp = (
                    disc.evidence_citations[0].file_path
                    if disc.evidence_citations
                    else "the repository code"
                )
                follow_up_prompt = (
                    f"In your previous response on '{topic}', you mentioned that '{claimed}'. "
                    f"Looking at `{citation_fp}`, how does the actual implementation handle this, "
                    f"and what are the architectural trade-offs?"
                )
                rubric_key_points.append(citation_fp)
                rubric_criteria.insert(0, f"Clarification of {claimed}")
            elif previous_evaluation is not None and previous_evaluation.weaknesses:
                weakness = previous_evaluation.weaknesses[0]
                follow_up_prompt = (
                    f"Following up on your answer regarding '{topic}': {weakness} "
                    f"How does this component address concurrency, failure modes, "
                    f"and edge cases in '{repo_id}'?"
                )
            else:
                follow_up_prompt = (
                    f"Following up on your answer regarding '{topic}': you discussed the "
                    f"main logic, but how does this component handle error recovery, "
                    f"edge cases, and unexpected inputs in '{repo_id}'?"
                )

            rubric = EvaluationRubric(
                criteria=rubric_criteria,
                key_points=rubric_key_points,
                max_score=10.0,
            )
            return GeneratedQuestion(
                question_text=follow_up_prompt,
                topic=topic,
                difficulty=difficulty,
                question_type="follow_up",
                code_references=context_chunks,
                rubric=rubric,
                is_follow_up=True,
                follow_up_for_turn=turn_index,
            )

        # Primary question generation
        question_text = ""
        rubric_criteria = []
        rubric_key_points = []

        if context_chunks:
            # Select chunk based on turn_index to vary questions across turns
            chunk_idx = turn_index % len(context_chunks)
            chunk = context_chunks[chunk_idx]

            if chunk.symbol_name:
                base_q = (
                    f"In `{chunk.file_path}`, examine `{chunk.symbol_name}`. "
                    f"Explain its core responsibility, architectural trade-offs, and how it "
                    f"integrates with the rest of '{repo_id}'."
                )
                rubric_key_points.append(chunk.symbol_name)
            else:
                lines = (
                    f"lines {chunk.start_line}-{chunk.end_line}"
                    if chunk.start_line and chunk.end_line
                    else "source code"
                )
                base_q = (
                    f"In `{chunk.file_path}` ({lines}), explain the design structure of this "
                    f"module and why this pattern is appropriate for '{topic}'."
                )
                rubric_key_points.append(chunk.file_path)

            rubric_criteria.extend(
                [
                    f"Understanding of {chunk.file_path}",
                    "Analysis of component boundaries and data flow",
                    "Identification of architectural trade-offs",
                ]
            )
            question_text = base_q
        else:
            # Documented fallback when no repository context is available
            question_text = (
                f"Explain the high-level architecture, module boundaries, and design patterns "
                f"used for '{topic}' in repository '{repo_id}'."
            )
            rubric_criteria.extend(
                [
                    f"High-level architecture of {topic}",
                    "System boundary definitions",
                    "Design pattern identification",
                ]
            )
            rubric_key_points.append(topic)

        # Ensure no duplicates against previously asked questions
        if question_text in previous_questions:
            focus_variant = (
                f" (Focus: concurrency and performance trade-offs in turn {turn_index + 1})"
            )
            question_text = f"{question_text}{focus_variant}"

        rubric = EvaluationRubric(
            criteria=rubric_criteria,
            key_points=rubric_key_points,
            max_score=10.0,
        )

        return GeneratedQuestion(
            question_text=question_text,
            topic=topic,
            difficulty=difficulty,
            question_type="architecture",
            code_references=context_chunks,
            rubric=rubric,
            is_follow_up=False,
            follow_up_for_turn=None,
        )

    def evaluate_answer(
        self,
        question: GeneratedQuestion,
        candidate_answer: str,
        context_chunks: list[ContextChunkRef],
        turn_index: int,
        follow_up_count: int,
        max_follow_ups: int,
    ) -> AnswerEvaluationResult:
        """Deterministically score candidate answer across accuracy, grounding, and reasoning."""
        cleaned = candidate_answer.strip()
        if not cleaned:
            raise InvalidAnswerError("Candidate answer cannot be empty or purely whitespace.")

        answer_lower = cleaned.lower()
        key_points = [k.lower() for k in question.rubric.key_points]
        matched_points = [kp for kp in key_points if kp in answer_lower]

        # Check for reasoning and architectural keywords
        reasoning_words = [
            "because",
            "trade-off",
            "architecture",
            "pattern",
            "interface",
            "module",
            "design",
            "handle",
            "ensure",
            "decouple",
            "isolate",
            "scale",
        ]
        has_reasoning = any(rw in answer_lower for rw in reasoning_words)
        is_detailed = len(cleaned) >= 60

        # Score calculation
        if not is_detailed and not matched_points:
            # Very short or superficial answer
            tech_acc = 4.0
            grounding = 3.0
            reasoning = 3.5
            overall = 3.5
            correctness = False
            strengths = ["Candidate provided an initial response."]
            weaknesses = [
                "Answer lacks architectural detail.",
                "Did not reference repository symbols or files.",
            ]
            feedback = (
                "Your answer was too brief to demonstrate technical mastery. "
                "Cite specific files, classes, or design patterns."
            )
            suggestions = ["Explain how the component handles data flow and error states."]
            should_follow = follow_up_count < max_follow_ups
        elif matched_points or (is_detailed and has_reasoning):
            # Strong, grounded answer
            tech_acc = 8.5
            grounding = 8.5 if matched_points else 7.0
            reasoning = 8.0 if has_reasoning else 7.0
            overall = round((0.4 * tech_acc) + (0.3 * grounding) + (0.3 * reasoning), 1)
            correctness = True
            strengths = [
                "Directly addressed the question topic.",
                "Demonstrated awareness of module responsibilities.",
            ]
            weaknesses = [] if overall >= 8.0 else ["Could expand further on failure modes."]
            feedback = "Solid explanation showing good familiarity with repository architecture."
            suggestions = ["Consider detailing performance under high concurrency."]
            should_follow = (overall < 7.5) and (follow_up_count < max_follow_ups)
        else:
            # Average answer
            tech_acc = 6.5
            grounding = 5.5
            reasoning = 6.0
            overall = 6.0
            correctness = True
            strengths = ["Understands the general concept."]
            weaknesses = ["Lacks specific grounding in repository code."]
            feedback = "Adequate conceptual understanding, but needs tighter connection to code."
            suggestions = ["Reference the actual source files and methods in your response."]
            should_follow = follow_up_count < max_follow_ups

        # Enforce max_follow_ups upper bound
        if follow_up_count >= max_follow_ups:
            should_follow = False

        return AnswerEvaluationResult(
            technical_accuracy=tech_acc,
            codebase_grounding=grounding,
            reasoning_and_depth=reasoning,
            overall_score=overall,
            correctness=correctness,
            strengths=strengths,
            weaknesses=weaknesses,
            feedback=feedback,
            suggested_improvements=suggestions,
            should_follow_up=should_follow,
        )

    def generate_report(
        self,
        interview_id: str,
        repo_id: str,
        turns: list[InterviewTurn],
    ) -> FinalReportResult:
        """Aggregate turn results into a cohesive final interview report."""
        scores: list[float] = []
        weak_topics: list[str] = []
        strong_topics: list[str] = []

        for t in turns:
            ev = t.get("evaluation") or {}
            score = ev.get("overall_turn_score")
            topic = t.get("topic", "General")
            if isinstance(score, (int, float)):
                scores.append(float(score))
                if float(score) < 7.0:
                    if topic not in weak_topics:
                        weak_topics.append(topic)
                else:
                    if topic not in strong_topics:
                        strong_topics.append(topic)

        avg_score = round(sum(scores) / len(scores), 2) if scores else 0.0

        if avg_score >= 8.0:
            summary = (
                f"Candidate demonstrated advanced technical mastery and strong architectural "
                f"comprehension of the '{repo_id}' repository across {len(turns)} evaluated turns."
            )
            recommendations = [
                "Maintain deep codebase awareness across evolving feature branches.",
                "Continue contributing to architectural documentation and design RFCs.",
            ]
        elif avg_score >= 6.0:
            summary = (
                f"Candidate showed solid fundamental understanding of '{repo_id}', but had "
                f"occasional gaps in codebase grounding or edge case analysis."
            )
            recommendations = [
                "Review internal error handling flows and module boundaries.",
                "Practice referencing concrete class and function implementations.",
            ]
        else:
            summary = (
                f"Candidate struggled to articulate the design decisions and implementation "
                f"details of '{repo_id}'."
            )
            recommendations = [
                "Spend time studying the codebase structure and component interactions.",
                "Review core design patterns used throughout the project.",
            ]

        return FinalReportResult(
            interview_id=interview_id,
            repo_id=repo_id,
            total_turns=len(turns),
            average_score=avg_score,
            weak_topics=weak_topics,
            strong_topics=strong_topics,
            summary=summary,
            recommendations=recommendations,
            completed_at=now_iso(),
        )
