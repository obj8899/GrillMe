"""Typed domain exceptions for the GrillMe interview orchestration subsystem."""


class InterviewError(Exception):
    """Base exception for all interview state machine and orchestration errors."""


class InterviewNotFoundError(InterviewError):
    """Raised when an interview session cannot be found in the checkpoint database."""

    def __init__(self, interview_id: str) -> None:
        self.interview_id = interview_id
        super().__init__(f"Interview session '{interview_id}' was not found.")


class InterviewStateError(InterviewError):
    """Raised when an operation is invalid for the interview's current lifecycle state."""

    def __init__(self, interview_id: str, current_status: str, detail: str) -> None:
        self.interview_id = interview_id
        self.current_status = current_status
        self.detail = detail
        super().__init__(
            f"Interview '{interview_id}' in state '{current_status}' cannot proceed: {detail}"
        )


class InterviewRepositoryError(InterviewError):
    """Raised when the target repository is invalid or not indexed."""

    def __init__(self, repo_id: str, detail: str) -> None:
        self.repo_id = repo_id
        self.detail = detail
        super().__init__(f"Repository '{repo_id}' error: {detail}")


class InvalidAnswerError(InterviewError):
    """Raised when candidate input is empty, malformed, or exceeds constraints."""

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(f"Invalid candidate answer: {detail}")


class CheckpointerError(InterviewError):
    """Raised when the SQLite checkpointer database encounters a connection or query error."""

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(f"Checkpointer storage error: {detail}")
