"""Abstract base class for LLM providers."""

from abc import ABC, abstractmethod
from typing import TypeVar

from pydantic import BaseModel

from backend.app.llm.models import LLMRequest, LLMResponse

T = TypeVar("T", bound=BaseModel)


class BaseLLMProvider(ABC):
    """Abstract interface defining required capabilities for any LLM provider."""

    @abstractmethod
    async def generate_text(self, request: LLMRequest) -> LLMResponse:
        """Generate unstructured natural language text from the model.

        Args:
            request: The prompt, instructions, and generation parameters.

        Returns:
            Standardized LLMResponse with generated text and metadata.
        """

    @abstractmethod
    async def generate_structured(
        self, request: LLMRequest, response_model: type[T]
    ) -> tuple[T, LLMResponse]:
        """Generate structured data parsed and validated into a Pydantic model.

        Args:
            request: The prompt, instructions, and generation parameters.
            response_model: Pydantic model class to validate the structured output against.

        Returns:
            Tuple of (validated Pydantic instance, LLMResponse).
        """

    @abstractmethod
    async def health_check(self) -> bool:
        """Check if provider is configured and available."""

    async def aclose(self) -> None:  # noqa: B027
        """Release underlying HTTP connections or resources (default no-op)."""
