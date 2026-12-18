"""High-level interview orchestration service managing LangGraph sessions and lifecycle."""

import uuid
from typing import Any, cast

from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from backend.app.evaluation.pipeline import EvaluationPipeline
from backend.app.intelligence.blueprint import InterviewBlueprintGenerator
from backend.app.intelligence.cache import ProfileCache
from backend.app.intelligence.memory import ConversationMemoryController
from backend.app.interview.checkpointer import (
    SQLiteCheckpointerManager,
    make_thread_config,
)
from backend.app.interview.engine.base import BaseInterviewEngine
from backend.app.interview.engine.mock import MockInterviewEngine
from backend.app.interview.exceptions import (
    InterviewNotFoundError,
    InterviewStateError,
    InvalidAnswerError,
)
from backend.app.interview.graph import build_interview_graph
from backend.app.interview.models import (
    CreateInterviewRequest,
    InterviewResponse,
)
from backend.app.interview.state import (
    InterviewState,
    create_initial_interview_state,
    now_iso,
)
from backend.app.rag.exceptions import RepositoryNotIndexedError
from backend.app.rag.services.retrieval_service import RetrievalService
from backend.app.rag.vector_store.base import VectorStore
from backend.app.reporting.models import ComprehensiveReport
from backend.app.reporting.synthesizer import (
    BaseReportSynthesizer,
    DeterministicReportSynthesizer,
)


class InterviewService:
    """Orchestrates LangGraph technical interviews, checkpointer state, and answers."""

    def __init__(
        self,
        retrieval_service: RetrievalService,
        vector_store: VectorStore,
        checkpointer_manager: SQLiteCheckpointerManager,
        engine: BaseInterviewEngine | None = None,
        pipeline: EvaluationPipeline | None = None,
        synthesizer: BaseReportSynthesizer | None = None,
        profile_cache: ProfileCache | None = None,
        blueprint_generator: InterviewBlueprintGenerator | None = None,
    ) -> None:
        self.retrieval_service = retrieval_service
        self.vector_store = vector_store
        self.checkpointer_manager = checkpointer_manager
        self.engine = engine or MockInterviewEngine()
        self.pipeline = pipeline or (
            EvaluationPipeline(retrieval_service=self.retrieval_service)
            if self.retrieval_service
            else None
        )
        self.synthesizer = synthesizer or DeterministicReportSynthesizer()
        self.profile_cache = profile_cache
        self.blueprint_generator = blueprint_generator or InterviewBlueprintGenerator()

        # Build persistent graph connected to the shared SQLite checkpointer
        self._graph: CompiledStateGraph[InterviewState, Any, Any, Any] = build_interview_graph(
            retrieval_service=self.retrieval_service,
            engine=self.engine,
            checkpointer=self.checkpointer_manager.get_saver(),
            pipeline=self.pipeline,
            synthesizer=self.synthesizer,
        )

    def create_interview(self, request: CreateInterviewRequest) -> InterviewResponse:
        """Create a new interview, verify repository indexing, and start the graph.

        Args:
            request: CreateInterviewRequest with repository and configuration parameters.

        Returns:
            InterviewResponse containing the initial question and waiting_for_answer status.

        Raises:
            RepositoryNotIndexedError: If the repository has not been indexed in ChromaDB.
            InvalidRepoIdentifierError: If the repository identifier is invalid.
        """
        canonical_repo_id = RetrievalService.resolve_repo_id(request.repo_id, request.repo_url)

        if not self.vector_store.is_repo_indexed(canonical_repo_id):
            raise RepositoryNotIndexedError(canonical_repo_id)

        interview_id = f"int_{uuid.uuid4().hex[:12]}"
        config = make_thread_config(interview_id)

        profile = None
        meta_summary = self.vector_store.get_repo_metadata_summary(canonical_repo_id)
        content_hashes = meta_summary.get("content_hashes") or []
        commit_shas = meta_summary.get("commit_shas") or []
        expected_content_hash = (
            str(content_hashes[0]) if len(content_hashes) == 1 else None
        )
        expected_commit_sha = str(commit_shas[0]) if len(commit_shas) == 1 else None
        expected_index_fp_raw = meta_summary.get("index_fingerprint")
        expected_index_fp = str(expected_index_fp_raw) if expected_index_fp_raw else None

        if self.profile_cache is not None:
            profile = self.profile_cache.get_verified(
                canonical_repo_id,
                expected_content_hash=expected_content_hash,
                expected_index_fingerprint=expected_index_fp,
                expected_commit_sha=expected_commit_sha,
            )
        if profile is not None:
            blueprint = self.blueprint_generator.generate_from_profile(
                profile=profile,
                interview_type=request.interview_type,
                difficulty=request.difficulty,
                initial_topic=request.initial_topic,
            )
        else:
            blueprint = self.blueprint_generator.generate_fallback(
                repo_id=canonical_repo_id,
                initial_topic=request.initial_topic,
                interview_type=request.interview_type,
                difficulty=request.difficulty,
            )

        memory = ConversationMemoryController.initialize(
            blueprint=blueprint,
            initial_topic=request.initial_topic,
        )

        initial_state = create_initial_interview_state(
            interview_id=interview_id,
            repo_id=canonical_repo_id,
            max_turns=request.max_turns,
            max_follow_ups=request.max_follow_ups,
            candidate_id=request.candidate_id,
            initial_topic=request.initial_topic,
            blueprint=blueprint.model_dump(mode="json"),
            memory=memory.to_dict(),
            interview_stage=memory.state.current_stage.value,
            difficulty=request.difficulty,
            interview_type=request.interview_type,
            indexed_version={
                "content_hash": expected_content_hash,
                "index_fingerprint": expected_index_fp,
                "commit_sha": expected_commit_sha,
            },
        )

        # Run until the first await_answer interrupt
        self._graph.invoke(initial_state, config=config)

        snapshot = self._graph.get_state(config)
        return InterviewResponse.from_state(cast(InterviewState, snapshot.values))

    def get_interview(self, interview_id: str) -> InterviewResponse:
        """Retrieve the current state, question, history, and report for an interview.

        Args:
            interview_id: Unique interview identifier.

        Returns:
            InterviewResponse with sanitized session progress.

        Raises:
            InterviewNotFoundError: If no interview exists with the provided ID.
        """
        config = make_thread_config(interview_id)
        snapshot = self._graph.get_state(config)

        if not snapshot.values:
            raise InterviewNotFoundError(interview_id)

        return InterviewResponse.from_state(cast(InterviewState, snapshot.values))

    def submit_answer(self, interview_id: str, answer: str) -> InterviewResponse:
        """Submit a candidate response and resume graph execution.

        Args:
            interview_id: Unique interview identifier.
            answer: Candidate's technical answer text.

        Returns:
            InterviewResponse reflecting the next question or final completed report.

        Raises:
            InterviewNotFoundError: If interview does not exist.
            InvalidAnswerError: If answer is empty or whitespace.
            InterviewStateError: If interview is completed, cancelled, or not awaiting an answer.
        """
        cleaned_answer = answer.strip()
        if not cleaned_answer:
            raise InvalidAnswerError("Candidate answer cannot be empty or purely whitespace.")

        config = make_thread_config(interview_id)
        snapshot = self._graph.get_state(config)

        if not snapshot.values:
            raise InterviewNotFoundError(interview_id)

        current_status = snapshot.values.get("status")
        if current_status == "completed":
            raise InterviewStateError(
                interview_id, "completed", "Interview has already been completed."
            )
        if current_status == "cancelled":
            raise InterviewStateError(interview_id, "cancelled", "Interview has been cancelled.")
        if current_status != "waiting_for_answer":
            raise InterviewStateError(
                interview_id,
                str(current_status),
                "Interview is not currently waiting for an answer.",
            )

        # Idempotency check: verify graph is paused at await_answer
        if snapshot.next != ("await_answer",):
            raise InterviewStateError(
                interview_id,
                str(current_status),
                "Answer has already been submitted for this turn.",
            )

        # Resume execution with the candidate's answer
        self._graph.invoke(Command(resume=cleaned_answer), config=config)

        updated_snapshot = self._graph.get_state(config)
        return InterviewResponse.from_state(cast(InterviewState, updated_snapshot.values))

    def cancel_interview(self, interview_id: str) -> InterviewResponse:
        """Cancel an active interview session.

        Repeated calls on an already cancelled interview are idempotent.

        Args:
            interview_id: Unique interview identifier.

        Returns:
            InterviewResponse reflecting cancelled status.

        Raises:
            InterviewNotFoundError: If interview does not exist.
            InterviewStateError: If interview is already completed.
        """
        config = make_thread_config(interview_id)
        snapshot = self._graph.get_state(config)

        if not snapshot.values:
            raise InterviewNotFoundError(interview_id)

        current_status = snapshot.values.get("status")
        if current_status == "cancelled":
            return InterviewResponse.from_state(cast(InterviewState, snapshot.values))

        if current_status == "completed":
            raise InterviewStateError(
                interview_id,
                "completed",
                "Cannot cancel an interview that has already been completed.",
            )

        self._graph.update_state(config, {"status": "cancelled", "updated_at": now_iso()})
        updated_snapshot = self._graph.get_state(config)
        return InterviewResponse.from_state(cast(InterviewState, updated_snapshot.values))

    def resume_interview(self, interview_id: str) -> InterviewResponse:
        """Resume inspection for a reconnecting candidate.

        Args:
            interview_id: Unique interview identifier.

        Returns:
            Current InterviewResponse.

        Raises:
            InterviewNotFoundError: If interview does not exist.
        """
        return self.get_interview(interview_id)

    def get_interview_report(self, interview_id: str) -> ComprehensiveReport:
        """Retrieve the synthesized post-interview performance report for a completed session.

        Args:
            interview_id: Unique interview identifier.

        Returns:
            ComprehensiveReport synthesized performance report.

        Raises:
            InterviewNotFoundError: If interview does not exist.
            InterviewStateError: If interview is not yet completed.
        """
        config = make_thread_config(interview_id)
        snapshot = self._graph.get_state(config)

        if not snapshot.values:
            raise InterviewNotFoundError(interview_id)

        current_status = snapshot.values.get("status")
        summary_dict = snapshot.values.get("summary_report")

        if summary_dict:
            if not summary_dict.get("report_version") and snapshot.values.get("turns"):
                reconstructed = self.synthesizer.synthesize_from_state(
                    cast(InterviewState, snapshot.values)
                )
                if summary_dict.get("overall_score") is not None:
                    frozen_score = float(summary_dict["overall_score"])
                    reconstructed.overall_score = frozen_score
                    if reconstructed.executive_assessment is not None:
                        reconstructed.executive_assessment.overall_official_score = frozen_score
                return reconstructed
            return ComprehensiveReport.model_validate(summary_dict)

        if current_status == "completed":
            return self.synthesizer.synthesize_from_state(cast(InterviewState, snapshot.values))

        raise InterviewStateError(
            interview_id=interview_id,
            current_status=str(current_status),
            detail=(
                f"Report is not available because the interview is in '{current_status}' state. "
                "Only completed interviews have finalized reports."
            ),
        )
