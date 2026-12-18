"""Answer evaluation node for the GrillMe LangGraph interview state machine."""

import logging
from typing import Any

from langchain_core.runnables.config import RunnableConfig

from backend.app.evaluation.pipeline import EvaluationPipeline
from backend.app.intelligence.blueprint import InterviewBlueprint, InterviewStage
from backend.app.intelligence.memory import ConversationMemoryController
from backend.app.intelligence.progression import AdaptiveProgressionController
from backend.app.interview.engine.base import BaseInterviewEngine
from backend.app.interview.engine.mock import MockInterviewEngine
from backend.app.interview.engine.models import (
    AnswerEvaluationResult,
    ContextChunkRef,
    EvaluationRubric,
    GeneratedQuestion,
)
from backend.app.interview.exceptions import InvalidAnswerError
from backend.app.interview.state import (
    InterviewState,
    InterviewTurn,
    now_iso,
)

logger = logging.getLogger(__name__)


def node_evaluate_answer(
    state: InterviewState,
    config: RunnableConfig | None = None,
    engine: BaseInterviewEngine | None = None,
    pipeline: EvaluationPipeline | None = None,
) -> dict[str, Any]:
    """Score candidate answer against question, rubric, and code evidence.

    Uses injected EvaluationPipeline for targeted retrieval and fact-checking,
    with safe fallback to BaseInterviewEngine. Appends turn record to state['turns'],
    updates ConversationMemoryController when active, and enforces turn budgets.
    """
    candidate_answer = state.get("latest_answer")
    if not candidate_answer or not candidate_answer.strip():
        raise InvalidAnswerError("Candidate answer cannot be evaluated because it is empty.")

    active_engine = engine or MockInterviewEngine()
    if config:
        cfg_engine = config.get("configurable", {}).get("engine")
        if isinstance(cfg_engine, BaseInterviewEngine):
            active_engine = cfg_engine

    active_pipeline = pipeline
    if config:
        cfg_pipeline = config.get("configurable", {}).get("pipeline")
        if isinstance(cfg_pipeline, EvaluationPipeline):
            active_pipeline = cfg_pipeline

    current_turn = state.get("current_turn", 0)
    max_turns = state.get("max_turns", 5)
    follow_up_count = state.get("follow_up_count", 0)
    max_follow_ups = state.get("max_follow_ups", 2)
    topic = state.get("current_topic") or "General"
    is_follow_up = follow_up_count > 0

    raw_rubric = state.get("current_rubric") or {}
    rubric = EvaluationRubric(
        criteria=raw_rubric.get("criteria", []),
        key_points=raw_rubric.get("key_points", []),
        max_score=float(raw_rubric.get("max_score", 10.0)),
        stage=raw_rubric.get("stage"),
        investigation_angle=raw_rubric.get("investigation_angle"),
        question_intent=raw_rubric.get("question_intent"),
        applicable_dimensions=raw_rubric.get("applicable_dimensions"),
        dimension_weights=raw_rubric.get("dimension_weights"),
        expected_concepts=raw_rubric.get("expected_concepts", []),
    )

    plan_dict_pre = state.get("current_plan")
    plan_stage_str = (
        str(plan_dict_pre["stage"])
        if isinstance(plan_dict_pre, dict) and plan_dict_pre.get("stage")
        else state.get("interview_stage")
    )
    plan_angle_str = (
        str(plan_dict_pre["angle"])
        if isinstance(plan_dict_pre, dict) and plan_dict_pre.get("angle")
        else None
    )
    plan_target_mods = (
        [str(m) for m in (plan_dict_pre.get("target_modules") or []) if m]
        if isinstance(plan_dict_pre, dict)
        else None
    )

    plan_obj_str = (
        str(plan_dict_pre.get("objective") or "")
        if isinstance(plan_dict_pre, dict)
        else ""
    )
    bounded_hist = [
        {
            "turn_index": t.get("turn_index"),
            "topic": t.get("topic"),
            "question": t.get("question"),
            "candidate_answer": t.get("candidate_answer"),
        }
        for t in list(state.get("turns", []))[-4:]
        if isinstance(t, dict)
    ]

    evaluation: AnswerEvaluationResult
    shadow_comparison_dump: dict[str, Any] | None = None
    if active_pipeline is not None:
        # Use Phase 4 targeted RAG search and fact-checking pipeline
        evaluation = active_pipeline.evaluate_turn(
            question=state.get("current_question") or "",
            candidate_answer=candidate_answer,
            repo_id=state["repo_id"],
            rubric=rubric,
            context_chunks=state.get("current_context") or None,
            target_modules=plan_target_mods,
            stage=str(plan_stage_str) if plan_stage_str else None,
            investigation_angle=plan_angle_str,
            pinned_version=(
                state.get("indexed_version")
                if isinstance(state.get("indexed_version"), dict)
                else None
            ),
            interview_id=state.get("interview_id"),
            turn_index=current_turn,
            is_follow_up=is_follow_up,
            investigation_objective=plan_obj_str,
            relevant_history=bounded_hist,
        )
        shadow_rec = getattr(active_pipeline, "last_shadow_record", None)
        if shadow_rec is not None and hasattr(shadow_rec, "model_dump"):
            shadow_comparison_dump = shadow_rec.model_dump(mode="json")
    else:
        # Fall back to active_engine.evaluate_answer(...)
        context_refs: list[ContextChunkRef] = []
        for c in state.get("current_context", []):
            try:
                context_refs.append(
                    ContextChunkRef(
                        file_path=c.get("file_path", "unknown"),
                        start_line=c.get("start_line"),
                        end_line=c.get("end_line"),
                        symbol_name=c.get("symbol_name"),
                        content=c.get("content", ""),
                        language=c.get("language", "text"),
                        score=float(c.get("score", 0.0)),
                    )
                )
            except Exception:
                continue

        reconstructed_q = GeneratedQuestion(
            question_text=state.get("current_question") or "",
            topic=topic,
            difficulty="medium",
            question_type="follow_up" if is_follow_up else "architecture",
            code_references=context_refs,
            rubric=rubric,
            is_follow_up=is_follow_up,
            follow_up_for_turn=current_turn if is_follow_up else None,
        )

        evaluation = active_engine.evaluate_answer(
            question=reconstructed_q,
            candidate_answer=candidate_answer,
            context_chunks=context_refs,
            turn_index=current_turn,
            follow_up_count=follow_up_count,
            max_follow_ups=max_follow_ups,
        )

    eval_dump = evaluation.model_dump()
    turn_record: InterviewTurn = {
        "turn_index": current_turn,
        "topic": topic,
        "context_chunks": list(state.get("current_context", [])),
        "question": state.get("current_question") or "",
        "rubric": state.get("current_rubric") or {},
        "candidate_answer": candidate_answer,
        "evaluation": eval_dump,
        "is_follow_up": is_follow_up,
        "follow_up_for_turn": current_turn if is_follow_up else None,
        "created_at": state.get("updated_at") or now_iso(),
        "answered_at": now_iso(),
    }

    updated_turns = list(state.get("turns", []))
    updated_turns.append(turn_record)

    # Adaptive follow-up routing decision:
    # 1. Evaluation findings warrant a follow-up (should_follow_up is True)
    # 2. Within follow-up budget for this topic (follow_up_count < max_follow_ups)
    # 3. Within overall interview turn budget (current_turn < max_turns)
    warrants_follow_up = bool(evaluation.should_follow_up)
    can_follow_up = (follow_up_count < max_follow_ups) and (current_turn < max_turns)

    if warrants_follow_up and can_follow_up:
        next_follow_up_count = follow_up_count + 1
        next_turn_idx = current_turn
        next_topic: str | None = topic
    else:
        next_follow_up_count = 0
        next_turn_idx = current_turn + 1
        next_topic = None

    # Update structured conversation memory & concept coverage if present in state
    raw_blueprint = state.get("blueprint")
    raw_memory = state.get("memory")
    updated_memory: dict[str, Any] | None = raw_memory if isinstance(raw_memory, dict) else None
    next_plan: dict[str, Any] | None = state.get("current_plan")
    next_stage: str | None = state.get("interview_stage")

    if isinstance(raw_memory, dict) or isinstance(raw_blueprint, dict):
        try:
            blueprint: InterviewBlueprint | None = (
                InterviewBlueprint.model_validate(raw_blueprint)
                if isinstance(raw_blueprint, dict) and raw_blueprint
                else None
            )
            if isinstance(raw_memory, dict) and raw_memory:
                memory = ConversationMemoryController.from_dict(raw_memory)
            elif blueprint is not None:
                memory = ConversationMemoryController.initialize(blueprint, initial_topic=topic)
            else:
                memory = None

            if memory is not None:
                plan_dict = state.get("current_plan") or {}
                plan_stage: InterviewStage | None = None
                if isinstance(plan_dict, dict) and plan_dict.get("stage"):
                    try:
                        plan_stage = InterviewStage(str(plan_dict["stage"]))
                    except ValueError:
                        plan_stage = None

                raw_alignment = (
                    plan_dict.get("question_alignment")
                    if isinstance(plan_dict, dict)
                    else None
                )
                alignment_val: Any = (
                    raw_alignment
                    if raw_alignment in ("aligned", "diverged", "unmapped")
                    else None
                )

                memory.record_turn_outcome(
                    turn_index=current_turn,
                    question=state.get("current_question") or "",
                    candidate_answer=candidate_answer,
                    evaluation_data=eval_dump,
                    stage=plan_stage,
                    concept_id=(
                        str(plan_dict["concept_id"])
                        if isinstance(plan_dict, dict) and plan_dict.get("concept_id")
                        else None
                    ),
                    topic=topic,
                    objective=(
                        str(plan_dict.get("objective", ""))
                        if isinstance(plan_dict, dict)
                        else ""
                    ),
                    angle=(
                        str(plan_dict.get("angle", ""))
                        if isinstance(plan_dict, dict)
                        else ""
                    ),
                    context_chunks=list(state.get("current_context", [])),
                    is_follow_up=is_follow_up,
                    blueprint=blueprint,
                    actual_concept_id=(
                        str(plan_dict["actual_concept_id"])
                        if isinstance(plan_dict, dict) and plan_dict.get("actual_concept_id")
                        else None
                    ),
                    question_alignment=alignment_val,
                    follow_up_count=follow_up_count,
                )

                # Plan follow-up objective/angle if continuing on follow-up turn
                if warrants_follow_up and can_follow_up and blueprint is not None:
                    planner = AdaptiveProgressionController()
                    fu_decision = planner.plan_next_step(
                        blueprint=blueprint,
                        memory=memory,
                        turn_index=next_turn_idx,
                        max_turns=max_turns,
                        follow_up_count=next_follow_up_count,
                        max_follow_ups=max_follow_ups,
                    )
                    memory.record_question_planned(
                        stage=fu_decision.stage,
                        concept_id=fu_decision.concept_id,
                        topic=fu_decision.topic or topic,
                        objective=fu_decision.objective,
                        angle=fu_decision.angle.value,
                        target_modules=fu_decision.target_modules,
                        revisit_reason=fu_decision.revisit_reason,
                        turn_index=next_turn_idx,
                    )
                    next_topic = fu_decision.topic or topic
                    next_plan = fu_decision.model_dump(mode="json")
                    next_stage = fu_decision.stage.value

                updated_memory = memory.to_dict()
        except Exception as exc:
            logger.warning("Failed updating conversation memory on evaluation turn: %s", exc)

    result: dict[str, Any] = {
        "turns": updated_turns,
        "latest_evaluation": eval_dump,
        "current_turn": next_turn_idx,
        "follow_up_count": next_follow_up_count,
        "current_topic": next_topic,
        "current_question": None,
        "latest_answer": None,
        "updated_at": now_iso(),
    }
    if updated_memory is not None:
        result["memory"] = updated_memory
    if next_plan is not None:
        result["current_plan"] = next_plan
    if next_stage is not None:
        result["interview_stage"] = next_stage
    if shadow_comparison_dump is not None:
        existing_shadows = list(state.get("shadow_comparisons") or [])
        existing_shadows.append(shadow_comparison_dump)
        result["shadow_comparisons"] = existing_shadows

    return result
