"""FastAPI route handlers for interview creation, answer submission, and lifecycle control."""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from fastapi.responses import PlainTextResponse

from backend.app.interview.dependencies import get_interview_service
from backend.app.interview.exceptions import (
    CheckpointerError,
    InterviewError,
    InterviewNotFoundError,
    InterviewRepositoryError,
    InterviewStateError,
    InvalidAnswerError,
)
from backend.app.interview.models import (
    AnswerRequest,
    CreateInterviewRequest,
    InterviewResponse,
)
from backend.app.interview.services.interview_service import InterviewService
from backend.app.rag.exceptions import InvalidRepoIdentifierError, RepositoryNotIndexedError
from backend.app.reporting.markdown_exporter import export_report_to_markdown
from backend.app.reporting.models import ComprehensiveReport

router = APIRouter(prefix="/interviews", tags=["interviews"])


@router.post(
    "",
    response_model=InterviewResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create and start a new interview session",
    description=(
        "Validates repository indexing, initializes the LangGraph state machine, "
        "retrieves initial code context, and presents the first question."
    ),
)
def create_interview(
    request: CreateInterviewRequest,
    service: Annotated[InterviewService, Depends(get_interview_service)],
) -> InterviewResponse:
    """Create a new technical interview session and generate the first question."""
    try:
        return service.create_interview(request)
    except RepositoryNotIndexedError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Repository '{exc.repo_id}' has not been indexed yet. Please index it first.",
        ) from exc
    except (InvalidRepoIdentifierError, InterviewRepositoryError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except CheckpointerError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to persist interview state checkpoint.",
        ) from exc
    except InterviewError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@router.get(
    "/{interview_id}",
    response_model=InterviewResponse,
    status_code=status.HTTP_200_OK,
    summary="Get interview state and turn history",
    description="Fetch the active question, turn history, and completed report for an interview.",
)
def get_interview(
    interview_id: str,
    service: Annotated[InterviewService, Depends(get_interview_service)],
) -> InterviewResponse:
    """Retrieve full progress, question history, and evaluations for an interview."""
    try:
        return service.get_interview(interview_id)
    except InterviewNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Interview session '{interview_id}' was not found.",
        ) from exc
    except CheckpointerError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to read interview state checkpoint.",
        ) from exc


@router.post(
    "/{interview_id}/answer",
    response_model=InterviewResponse,
    status_code=status.HTTP_200_OK,
    summary="Submit candidate answer to current question",
    description=(
        "Resumes the LangGraph execution thread, scores the candidate answer against the rubric, "
        "and advances to the next question, follow-up, or final report."
    ),
)
def submit_answer(
    interview_id: str,
    payload: AnswerRequest,
    service: Annotated[InterviewService, Depends(get_interview_service)],
) -> InterviewResponse:
    """Submit candidate answer and advance the interview state machine."""
    try:
        return service.submit_answer(interview_id, payload.answer)
    except InterviewNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Interview session '{interview_id}' was not found.",
        ) from exc
    except InvalidAnswerError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except InterviewStateError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=exc.detail,
        ) from exc
    except CheckpointerError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to update interview checkpoint.",
        ) from exc
    except InterviewError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


@router.post(
    "/{interview_id}/cancel",
    response_model=InterviewResponse,
    status_code=status.HTTP_200_OK,
    summary="Cancel an active interview session",
    description="Marks the interview as cancelled and prevents further answer submissions.",
)
def cancel_interview(
    interview_id: str,
    service: Annotated[InterviewService, Depends(get_interview_service)],
) -> InterviewResponse:
    """Cancel an ongoing interview session idempotently."""
    try:
        return service.cancel_interview(interview_id)
    except InterviewNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Interview session '{interview_id}' was not found.",
        ) from exc
    except InterviewStateError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=exc.detail,
        ) from exc
    except CheckpointerError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to update cancel status.",
        ) from exc


@router.post(
    "/{interview_id}/resume",
    response_model=InterviewResponse,
    status_code=status.HTTP_200_OK,
    summary="Resume and inspect an existing interview session",
    description="Allows a reconnecting candidate to safely recover their active question.",
)
def resume_interview(
    interview_id: str,
    service: Annotated[InterviewService, Depends(get_interview_service)],
) -> InterviewResponse:
    """Reload an active interview state checkpoint without submitting an answer."""
    try:
        return service.resume_interview(interview_id)
    except InterviewNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Interview session '{interview_id}' was not found.",
        ) from exc


@router.get(
    "/{interview_id}/report",
    response_model=ComprehensiveReport,
    status_code=status.HTTP_200_OK,
    summary="Get synthesized post-interview performance report",
    description=(
        "Retrieve the comprehensive technical performance report for a completed interview. "
        "Supports JSON (default) and GitHub-Flavored Markdown via the 'format' query parameter."
    ),
    responses={
        status.HTTP_200_OK: {
            "description": "Synthesized performance report in JSON or Markdown format.",
            "content": {
                "application/json": {
                    "schema": {"$ref": "#/components/schemas/ComprehensiveReport"}
                },
                "text/markdown": {"schema": {"type": "string"}},
            },
        },
        status.HTTP_404_NOT_FOUND: {"description": "Interview session not found."},
        status.HTTP_409_CONFLICT: {"description": "Interview has not completed yet."},
    },
)
def get_interview_report(
    interview_id: str,
    service: Annotated[InterviewService, Depends(get_interview_service)],
    format: Literal["json", "markdown"] = Query(
        default="json",
        description="Desired output format: 'json' (default) or 'markdown'",
    ),
) -> ComprehensiveReport | Response:
    """Retrieve post-interview performance report in JSON or Markdown format."""
    try:
        report = service.get_interview_report(interview_id)
        if format == "markdown":
            md_content = export_report_to_markdown(report)
            return PlainTextResponse(
                content=md_content,
                media_type="text/markdown",
            )
        return report
    except InterviewNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Interview session '{interview_id}' was not found.",
        ) from exc
    except InterviewStateError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=exc.detail,
        ) from exc
    except CheckpointerError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to read interview state checkpoint.",
        ) from exc
